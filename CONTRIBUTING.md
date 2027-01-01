# Contributing to Video2X

Thank you for considering contributing to Video2X. This document outlines the guidelines for contributing to ensure a smooth and effective development process. Should you have any questions or require assistance, please do not hesitate to reach out to the project maintainers.

## Commit Messages

Commit messages must follow the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) specification. This helps maintain a consistent and informative project history.

### Commit Message Format

```text
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

#### Common Types

- **feat**: A new feature
- **fix**: A bug fix
- **docs**: Documentation updates
- **perf**: Performance improvements that do not affect the code's behavior
- **style**: Changes that do not affect the code's functionality (e.g., formatting)
- **refactor**: Code changes that neither fix a bug nor add a feature
- **test**: Adding or modifying tests
- **chore**: Maintenance or other non-functional updates

#### Common Scopes

Including a scope is optional but is strongly encouraged. One commit should only address changes to a single module or component. If a change must affect multiple modules, use `*` as the scope.

- **avutils**: The audio/video utilities
- **conversions**: The video format conversion utilities
- **decoder**: The video decoder module
- **encoder**: The video encoder module
- **fsutils**: The file system utilities
- **logging**: Any logging-related changes
- **libplacebo**: The libplacebo filter
- **realesrgan**: The Real-ESRGAN filter
- **realcugan**: The Real-CUGAN filter
- **rife**: The RIFE frame interpolator
- **video2x**: The Video2X command-line interface

#### Example

```
feat(encoder): add support for specifying video pixel format

Add the `pix_fmt` field to the `EncoderConfig` struct to allow users to specify the pixel format for encoding.

Closes #12345
```

## Documentation of Changes

All changes must be documented in the `CHANGELOG.md` file. The changelog must adhere to the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

### Example Changelog Entry

```markdown
## [Unreleased]

### Added

- Support for specifying video pixel format in the encoder module (#12345).

### Fixed

- A memory leak in the video encoder module (#23456).
```

## Coding Standards

Following these standards keeps the codebase consistent and easy to review.

### Rust

- Format with `cargo fmt --all` (settings in `rustfmt.toml`).
- `cargo clippy --locked --workspace --all-targets -- -D warnings` must pass.
- `cargo test --locked --workspace` must pass. Add a regression test with each bug fix where practical.
- `unsafe` is for the FFmpeg and ncnn boundaries; keep it inside the wrappers (`ff.rs`, the `processors` modules) and say why each block is sound.

### C++

The only C++ in the tree is the ncnn shim in `crates/video2x-ncnn-sys/native`. Format it with `clang-format` using the project's `.clang-format` file.

## Submitting a Pull Request

1. **Fork the repository**: Create a personal fork of the project.
2. **Create a branch**: Create a new branch for your changes:
   ```bash
   git checkout -b <type>/<scope>
   ```
3. **Write code**: Make your changes, ensuring they adhere to the coding standards and are properly documented.
4. **Document changes**: Update `CHANGELOG.md` with your changes.
5. **Commit changes**: Write clear and descriptive commit messages using the Conventional Commits format.
6. **Push changes**: Push your branch to your fork:
   ```bash
   git push origin <type>/<scope>
   ```
7. **Open a pull request**: Submit your pull request to the `master` branch of the original repository. Include a clear description of the changes made and reference any relevant issues.

## Code Reviews

All pull requests will undergo a code review. Please expect feedback from the maintainers after you submit the pull request. We may need further information or changes before merging your pull request.
