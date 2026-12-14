# Contributing to iSpy-FRC

Thank you for your interest in contributing to iSpy-FRC!

iSpy-FRC aims to make computer vision more accessible to FIRST Robotics Competition teams across a range of hardware.

Contributions help improve camera support, inference backends, performance, reliability, documentation, and the overall experience for robotics teams.

We welcome contributions of all sizes, from fixing a typo to improving hardware acceleration or designing a new subsystem.

## 1. Ways to contribute

You can help by:

- Fixing bugs and reliability issues.
- Improving camera backends and frame acquisition.
- Improving inference backends, including hardware accelerators.
- Improving model and runtime compatibility.
- Improving performance, portability, and resource usage.
- Improving configuration, diagnostics, and error handling.
- Writing documentation, examples, and installation instructions.
- Reporting reproducible bugs and testing on different hardware.
- Reviewing proposed changes and suggesting improvements.

You do not need to contribute code to help the Project.

## 2. Before starting a large change

For substantial changes, open an issue or discussion before implementing the feature.

Explain the problem, your proposed solution, affected hardware, and important trade-offs.

This is especially helpful for new camera backends, inference integrations, plugin interfaces, and architectural changes.

For small, self-contained fixes, you can generally open a pull request directly.

## 3. Development guidelines

Please aim for code that is:

- **Focused:** Solves a clear problem without unrelated changes.
- **Maintainable:** Uses straightforward designs that future contributors can understand.
- **Compatible:** Preserves existing behavior unless a change is necessary.
- **Portable:** Considers supported operating systems, Python environments, cameras, and accelerators.
- **Diagnosable:** Provides useful errors when configuration, dependencies, or hardware initialization fails.
- **Documented:** Explains relevant configuration, requirements, limitations, and setup.

Follow the conventions of the surrounding code.

Avoid unnecessary dependencies and avoid silently swallowing errors that prevent a feature from working correctly.

## 4. Testing

Test your changes as thoroughly as reasonably possible.

In your pull request, explain:

- What changed and why.
- How you tested it.
- Relevant operating system, Python, hardware, and runtime versions.
- Whether testing used real hardware or a simulated environment.
- Any known limitations or untested configurations.

Do not claim support for hardware you have not tested.

## 5. Pull requests

A pull request should explain the problem, describe the implementation, identify relevant testing, and mention breaking changes or limitations.

Include documentation updates where appropriate and link related issues.

Maintainers may request revisions, further testing, or a narrower scope.

A submission is not guaranteed to be merged.

## 6. Contributor ownership and licensing

Contributor ownership matters to iSpy-FRC.

The Project aims to allow developers to improve iSpy-FRC without requiring them to surrender copyright ownership or grant automatic commercial relicensing rights.

### Your ownership

You retain copyright ownership of original work that You create and own.

Submitting a contribution does not automatically transfer copyright ownership to the Project Maintainer.

You may reuse Your original work in other projects, subject to third-party rights, applicable licenses, and other obligations.

### Project licensing

The original iSpy-FRC codebase is distributed under the PolyForm Noncommercial License 1.0.0.

Contributions accepted into the Project are intended to be distributed under the same noncommercial licensing model, subject to the contributor's ownership and the permissions actually obtained.

The Project does not automatically obtain commercial relicensing rights over contributed work.

### Commercial licensing

The Project Maintainer may consider offering a separate commercial license in the future.

Any commercial licensing of contributor-owned material requires additional permission from the relevant rights holders.

Contributors may agree or decline.

### Contributor agreement

Please review `CONTRIBUTOR_LICENSE_AGREEMENT.md`.

The agreement is currently a draft unless the Project Maintainer has explicitly announced that a finalized version has been adopted.

Do not assume that submitting a pull request means You have accepted a draft agreement.

### Existing contributions

Previously submitted contributions are not automatically covered by a newly adopted agreement.

The Project Maintainer must obtain any additional permissions required before relying on new licensing terms for existing contributions.

## 7. Third-party materials

Do not submit third-party code, model weights, datasets, documentation, or other materials without verifying that the Project can lawfully use them.

When submitting third-party material, identify:

- The original source.
- The copyright holder, if known.
- The applicable license.
- Attribution requirements.
- Redistribution restrictions.
- Relevant patent or other intellectual property restrictions.

Third-party materials remain subject to their original licenses.

See `THIRD_PARTY_LICENSES.md`.

## 8. Security

Do not publish passwords, private keys, access tokens, or sensitive security details in public issues or pull requests.

Use the repository's private security reporting channel if one is available.

## 9. Conduct

All contributors are expected to follow `CODE_OF_CONDUCT.md`.

Respectful technical disagreement is welcome.

Critique ideas and implementations constructively, and treat other contributors fairly.

## 10. Questions

If you have questions about architecture, testing, licensing, or whether a change fits the Project, ask before investing substantial effort.

You should have a reasonable opportunity to understand the contribution terms before agreeing to them.

Thank you for helping improve iSpy-FRC!