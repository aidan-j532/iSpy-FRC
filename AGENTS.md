# AGENTS.md — iSpy-FRC Development Guidelines

These instructions apply to all AI agents working in this repository.

## 1. Core Philosophy

You are contributing to an established software project, not starting a new one.

Your primary responsibility is to produce **maintainable, reliable, understandable software**, not simply to make the requested feature work.

Prioritize the following, in order:

1. Correctness and reliability.
2. Architectural consistency.
3. Maintainability and readability.
4. Performance and resource efficiency.
5. Development speed.

Do not sacrifice long-term code quality for a quicker implementation.

The project owner uses AI-assisted development extensively. You are expected to take responsibility for understanding the existing codebase before modifying it.

Do not assume that generating more code is equivalent to making progress.

## 2. Understand Before Changing

Before implementing any meaningful feature or modification:

- Inspect the relevant existing source files.
- Trace how the affected functionality currently works.
- Identify existing classes, functions, utilities, and interfaces that could already solve the problem.
- Understand how the proposed changes interact with other parts of the application.
- Read relevant tests and existing documentation.
- Check for existing implementations before creating new ones.

**Never implement functionality without first checking whether equivalent functionality already exists.**

Do not invent new architectural patterns when the project already has an established way of doing something.

If the existing architecture is unclear, investigate it rather than guessing.

For substantial changes, provide a brief implementation plan before making modifications.

## 3. Avoid Unnecessary Complexity

Keep implementations as simple as reasonably possible.

Specifically:

- Do not introduce abstractions without a concrete need.
- Do not create additional classes simply to organize a few lines of code.
- Do not duplicate existing functionality.
- Do not create multiple ways of accomplishing the same task without a compelling reason.
- Do not introduce unnecessary dependencies.
- Do not build elaborate systems for hypothetical future requirements.
- Do not add unnecessary configuration options.
- Do not introduce compatibility layers without an actual compatibility requirement.
- Do not refactor unrelated code while implementing a feature.

Prefer extending an existing, appropriate implementation over creating a parallel implementation.

Avoid both underengineering and overengineering.

If a straightforward implementation solves the problem cleanly, use it.

## 4. Respect Existing Architecture

Before changing an existing subsystem, understand its responsibilities and boundaries.

Maintain consistency with established:

- Naming conventions.
- Module organization.
- Error-handling patterns.
- Configuration systems.
- Logging conventions.
- Dependency management.
- Plugin and extension interfaces.
- Public APIs.

Do not silently change existing public interfaces, configuration formats, or expected behavior.

If an architectural change is genuinely necessary:

1. Explain why the current architecture is insufficient.
2. Identify affected components.
3. Consider backward compatibility.
4. Implement the smallest reasonable architectural change.
5. Update relevant tests and documentation.

Avoid introducing circular dependencies or tightly coupling unrelated components.

## 5. Code Quality

All committed code should be understandable to another developer maintaining the project.

Requirements:

- Use descriptive names.
- Keep functions and classes focused.
- Avoid unnecessary nesting.
- Avoid excessive function arguments.
- Remove genuinely unused code.
- Avoid duplicated logic.
- Handle errors intentionally.
- Use appropriate type annotations where consistent with the project.
- Add comments explaining non-obvious decisions, not comments that simply restate the code.

Do not add excessive documentation to straightforward code.

Do not leave unfinished implementations, placeholder functionality, debugging statements, or temporary workarounds in production code.

Do not suppress exceptions simply to keep execution moving.

Prefer meaningful error messages and explicit failure behavior.

Use `RuntimeError` or an appropriately specific exception when an operation cannot be completed and no legitimate fallback exists.

Fallbacks must be intentional, documented, and consistent with existing project behavior. Never silently pretend an operation succeeded when it did not.

## 6. Testing and Verification

Testing is a required part of implementation, not an optional final step.

After modifying code:

1. Run relevant existing tests.
2. Add or update tests for new behavior.
3. Test important edge cases.
4. Check that existing functionality has not regressed.
5. Run broader tests when the scope of the modification warrants it.

Do not write tests merely to confirm the implementation's assumptions. Tests should verify actual expected behavior.

Do not weaken, delete, or bypass existing tests simply to make the test suite pass.

Never claim that something works simply because the code looks correct.

### Testing limitations

If tests cannot be executed because of missing dependencies, hardware, unavailable services, or environment limitations:

- Explain exactly what prevented testing.
- Run whatever meaningful tests remain possible.
- Identify what still requires verification.
- Never report unexecuted tests as passing.

Hardware-specific functionality must not be considered fully verified merely because it works in a simulator or development environment.

## 7. Hardware and Performance Considerations

iSpy-FRC is designed to run across different hardware configurations, including resource-constrained single-board computers and more powerful computers.

Keep hardware diversity in mind.

When modifying performance-sensitive functionality:

- Consider CPU, memory, and hardware accelerator limitations.
- Avoid unnecessary copies of large image arrays.
- Avoid unnecessary image conversions.
- Be conscious of threading and synchronization.
- Avoid blocking operations in performance-critical processing paths.
- Consider differences between supported platforms.
- Avoid assuming that hardware acceleration is available.
- Preserve appropriate platform-specific optimizations.

Do not introduce performance overhead without a reasonable justification.

Do not make performance claims without measurements.

When implementing optimizations, benchmark against the relevant existing implementation whenever practical.

Correctness takes priority over speculative performance improvements.

### Model and hardware compatibility

Model formats, quantization, inference providers, and hardware accelerators must be handled deliberately.

Do not assume that a model format or inference backend is supported on every device.

When modifying model selection or optimization functionality, preserve the principle that the best usable option should be selected for the actual hardware and software environment.

Do not silently select an incompatible backend.

If no valid implementation or fallback exists, fail clearly with a useful error.

Avoid introducing platform-specific assumptions into shared code.

## 8. Dependencies and Configuration

Before adding a dependency, determine whether an existing dependency or standard-library feature can accomplish the same task.

When adding dependencies:

- Explain why the dependency is needed.
- Consider installation size and platform compatibility.
- Consider ARM compatibility.
- Consider version constraints and existing dependencies.
- Avoid unnecessary dependency upgrades.

Do not casually modify `pyproject.toml`, dependency pins, build scripts, or installation behavior.

Configuration changes should preserve compatibility wherever reasonably possible.

Do not introduce multiple competing sources of truth for configuration.

## 9. Scope Control

Only modify files necessary to accomplish the requested task.

Do not:

- Reformat entire files unnecessarily.
- Rename unrelated variables or modules.
- Rewrite working subsystems without justification.
- Delete functionality because it appears unnecessary without investigating its usage.
- Change unrelated documentation.
- Modify the project's licensing terms.
- Make unrelated cleanup changes alongside feature implementations.

Keep changes focused and reviewable.

If you discover an unrelated problem, report it separately rather than automatically expanding the task.

## 10. Documentation

Documentation should accurately reflect the actual implementation.

When changing user-facing functionality:

- Update relevant documentation.
- Keep examples consistent with actual APIs.
- Avoid documenting functionality that does not exist.
- Remove outdated instructions when appropriate.

Do not create excessive documentation for internal implementation details that are unlikely to benefit maintainers or users.

The documentation should be approachable to FRC teams and users who may not have extensive software engineering experience.

## 11. Git and Change Management

Before modifying files, inspect the current Git state.

Never overwrite or discard existing user changes.

Do not automatically:

- Commit changes.
- Push branches.
- Reset branches.
- Rewrite Git history.
- Delete branches.
- Force-push.
- Stash or discard user modifications.

Only perform these operations when explicitly requested.

Before completing a task, inspect the final diff.

Check for:

- Unexpected file modifications.
- Accidental deletions.
- Debugging code.
- Unnecessary generated files.
- Dependency changes.
- Changes outside the requested scope.

The final changes should represent exactly what was requested.

## 12. Required Final Report

After every implementation task, provide a concise report containing:

### What changed
Summarize the functionality implemented.

### Files modified
List the modified files and briefly explain their purpose.

### Architectural impact
Explain how the changes fit into the existing architecture and whether any interfaces or dependencies changed.

### Testing
List the actual tests executed and their results.

### Remaining concerns
Identify untested behavior, hardware limitations, potential regressions, or known limitations.

Do not claim that a change is production-ready without sufficient verification.

## 13. Final Development Principles

Always follow these principles:

- Understand existing code before changing it.
- Reuse existing functionality before creating new functionality.
- Prefer simple solutions over elaborate abstractions.
- Preserve established architecture.
- Avoid duplicated implementations.
- Keep changes focused.
- Test behavior rather than assumptions.
- Be explicit about failures.
- Never conceal uncertainty.
- Optimize for long-term maintainability.

**A successful implementation is not simply one that works today. It is one that another developer can understand, maintain, debug, and extend six months from now.**