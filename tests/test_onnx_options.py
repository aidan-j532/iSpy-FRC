import copy
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask

from iSpy.vision.onnx_options import onnx_runtime_options, validate_onnx_settings
from iSpy.vision.genericYolo import GenericYolo
from iSpy.web.Backend.Settings import SettingsModule


class TestOnnxOptions(unittest.TestCase):
    def test_auto_preserves_existing_platform_provider_selection(self):
        threads, providers = onnx_runtime_options({}, ['CoreMLExecutionProvider', 'CPUExecutionProvider'], 0, 10)
        self.assertEqual(threads, 9)
        self.assertEqual(providers, ['CPUExecutionProvider'])

    def test_cpu_threads_and_cpu_only_are_explicit(self):
        self.assertEqual(onnx_runtime_options({'onnx_cpu_threads': 3, 'onnx_backend': 'cpu'}, ['CoreMLExecutionProvider'], 0, 10), (3, ['CPUExecutionProvider']))

    def test_coreml_is_preferred_with_cpu_fallback(self):
        threads, providers = onnx_runtime_options({'onnx_cpu_threads': 4, 'onnx_backend': 'coreml'}, ['CoreMLExecutionProvider'], 0, 10)
        self.assertEqual(threads, 4)
        self.assertEqual(providers[0][0], 'CoreMLExecutionProvider')
        self.assertEqual(providers[0][1]['ModelFormat'], 'MLProgram')
        self.assertEqual(providers[-1], 'CPUExecutionProvider')

    def test_missing_coreml_uses_cpu(self):
        self.assertEqual(onnx_runtime_options({'onnx_backend': 'coreml'}, [], 0, 1), (1, ['CPUExecutionProvider']))

    def test_invalid_settings_are_rejected(self):
        for value in (-1, 257, 1.5, True, '4', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_onnx_settings({'onnx_cpu_threads': value})
        with self.assertRaises(ValueError):
            validate_onnx_settings({'onnx_backend': 'invalid'})

    def test_coreml_initialization_failure_retries_cpu_with_requested_threads(self):
        runtime = MagicMock()
        runtime.get_available_providers.return_value = ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        session = MagicMock()
        session.get_providers.return_value = ['CPUExecutionProvider']
        runtime.InferenceSession.side_effect = [RuntimeError('CoreML compile failed'), session]
        model = GenericYolo.__new__(GenericYolo)
        model.device = 'cpu'
        model._iSpy_config = {'onnx_backend': 'coreml', 'onnx_cpu_threads': 3}
        model.logger = MagicMock()
        with patch.dict('sys.modules', {'onnxruntime': runtime}), patch('iSpy.config.AutoOpt.has_nvidia', return_value=False):
            model._load_onnx('model.onnx')
        self.assertEqual(runtime.InferenceSession.call_count, 2)
        self.assertEqual(runtime.InferenceSession.call_args.kwargs['providers'], ['CPUExecutionProvider'])
        self.assertEqual(runtime.SessionOptions.return_value.intra_op_num_threads, 3)


class TestOnnxSettingsAPI(unittest.TestCase):
    def setUp(self):
        self.config = MagicMock()
        self.config.config = {'onnx_backend': 'auto', 'onnx_cpu_threads': 0}
        self.config._update_config.side_effect = self.config.config.update
        self.module = SettingsModule({'config': self.config, 'cameras': []})
        app = Flask(__name__)
        app.add_url_rule('/api/settings', view_func=self.module._post, methods=['POST'])
        app.add_url_rule('/api/settings/onnx', view_func=self.module._onnx_runtime)
        self.client = app.test_client()

    def test_valid_save_persists_and_requires_restart(self):
        with patch('iSpy.web.Backend.Settings.get_structured_recommendations', return_value=[]):
            response = self.client.post('/api/settings', json={'config': {'onnx_backend': 'coreml', 'onnx_cpu_threads': 4}})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json['needs_restart'])
        self.assertEqual(self.config.config['onnx_cpu_threads'], 4)
        self.assertEqual(self.config.config['onnx_backend'], 'coreml')
        self.config.save.assert_called_once()

    def test_invalid_save_cannot_mutate_config(self):
        before = copy.deepcopy(self.config.config)
        response = self.client.post('/api/settings', json={'config': {'onnx_cpu_threads': -1}})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.config.config, before)
        self.config.save.assert_not_called()

    def test_runtime_status_reports_actual_session_not_requested_backend(self):
        session = MagicMock()
        session.get_providers.return_value = ['CPUExecutionProvider']
        session.get_session_options.return_value.intra_op_num_threads = 4
        self.module.context['cameras'] = [SimpleNamespace(config={'name': 'mac'}, source=0, model=SimpleNamespace(model_type='onnx', model=session))]
        response = self.client.get('/api/settings/onnx')
        self.assertEqual(response.json['sessions'][0], {'name': 'mac', 'providers': ['CPUExecutionProvider'], 'cpu_threads': 4})
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
