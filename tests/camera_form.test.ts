import {test, expect} from 'bun:test';
import {readFileSync} from 'node:fs';

test('every camera editor section has definitions for all of its fields', () => {
  const template = readFileSync(new URL('../iSpy/web/templates/cameras.html', import.meta.url), 'utf8');
  const sections = template.match(/const COMMON_SECTIONS = ([\s\S]*?);/)?.[1];
  const fields = template.match(/const COMMON_FIELDS = ([\s\S]*?\n});/)?.[1];
  if (!sections || !fields) throw Error('Camera editor common field declarations not found.');
  const form = new Function('CAMERA_ADMIN', '_posUnit', `return {sections: ${sections}, fields: ${fields}};`)(false, () => 'in');
  const missing = form.sections.flatMap((section: {title: string; fields: string[]}) =>
    section.fields.filter(key => !form.fields[key]).map(key => `${section.title}: ${key}`));
  expect(missing).toEqual([]);
});
