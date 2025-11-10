# Contributing to Ollama-ADK Integration Platform

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

Please be respectful and constructive in all interactions. We aim to maintain a welcoming and inclusive community.

## Getting Started

### Prerequisites

- Python 3.11 or higher
- Ollama installed locally
- Git
- Basic understanding of async Python

### Setup Development Environment

1. Fork the repository on GitHub
2. Clone your fork locally:

```bash
git clone https://github.com/yourusername/ollama-adk-python.git
cd ollama-adk-python
```

3. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

4. Install development dependencies:

```bash
pip install -r requirements-dev.txt
pip install -e .
```

5. Install pre-commit hooks:

```bash
pre-commit install
```

## Development Workflow

### Creating a Branch

Create a feature branch from `main`:

```bash
git checkout -b feature/your-feature-name
```

Branch naming conventions:
- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation changes
- `refactor/` - Code refactoring
- `test/` - Test additions or modifications

### Making Changes

1. Make your changes in your feature branch
2. Add tests for new functionality
3. Ensure all tests pass
4. Update documentation as needed
5. Follow code style guidelines

### Code Style

We use several tools to maintain code quality:

**Black** for code formatting:
```bash
black ollama_adk tests
```

**Ruff** for linting:
```bash
ruff check ollama_adk tests
```

**MyPy** for type checking:
```bash
mypy ollama_adk
```

Run all checks:
```bash
# Format and lint
black ollama_adk tests
ruff check --fix ollama_adk tests
mypy ollama_adk
```

### Running Tests

Run the test suite:

```bash
# All tests
pytest

# With coverage
pytest --cov=ollama_adk --cov-report=html

# Specific test file
pytest tests/unit/test_config.py

# Integration tests (requires Ollama)
pytest tests/integration/ -v
```

### Writing Tests

- Write tests for all new functionality
- Aim for >80% code coverage
- Use descriptive test names
- Include both unit and integration tests where appropriate

Example test structure:

```python
import pytest
from ollama_adk import OllamaADKProvider, OllamaConfig


class TestFeature:
    """Tests for the new feature."""

    def test_basic_functionality(self):
        """Test basic functionality."""
        # Arrange
        config = OllamaConfig(model_name="test")

        # Act
        result = some_function(config)

        # Assert
        assert result is not None

    @pytest.mark.asyncio
    async def test_async_functionality(self):
        """Test async functionality."""
        provider = OllamaADKProvider()
        result = await provider.health_check()
        assert result is True
```

### Documentation

Update documentation for:
- New features
- API changes
- Configuration options
- Examples

Documentation locations:
- `README.md` - Main documentation
- `docs/` - Detailed documentation
- Docstrings - All public APIs
- `examples/` - Usage examples

Docstring format:

```python
def function_name(param1: str, param2: int) -> bool:
    """Brief description.

    Detailed description if needed.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When validation fails
    """
    pass
```

### Commit Messages

Follow conventional commits format:

```
type(scope): brief description

Detailed description if needed.

Fixes #issue_number
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Test additions or changes
- `chore`: Maintenance tasks

Examples:

```
feat(provider): add support for function calling

Implemented function calling support in OllamaADKProvider
to enable tool use in agent workflows.

Fixes #123
```

```
fix(context): handle edge case in token estimation

Fixed bug where extremely long messages caused
incorrect token estimates.

Closes #456
```

## Submitting Changes

### Pull Request Process

1. Ensure all tests pass
2. Update documentation
3. Push your changes to your fork
4. Create a pull request from your fork to the main repository
5. Fill out the pull request template
6. Wait for review

Pull request checklist:
- [ ] Tests pass locally
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] Commit messages follow conventions
- [ ] Branch is up to date with main

### Pull Request Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
Describe testing performed

## Checklist
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] Code formatted with black
- [ ] Linting passes
- [ ] Type checking passes
```

### Code Review

- Be responsive to feedback
- Make requested changes promptly
- Ask questions if anything is unclear
- Be respectful and professional

## Areas for Contribution

### High Priority

- Additional test coverage
- Performance optimizations
- Documentation improvements
- Bug fixes

### Feature Requests

- Function calling/tool use support
- Advanced context compression
- Multi-model orchestration
- Monitoring dashboard
- Additional examples

### Good First Issues

Issues labeled `good-first-issue` are great for new contributors:
- Documentation improvements
- Adding examples
- Test coverage
- Small bug fixes

## Community

### Getting Help

- GitHub Issues - Bug reports and feature requests
- GitHub Discussions - Questions and discussions
- Code reviews - Learn from feedback

### Reporting Bugs

Use the bug report template:

```markdown
**Describe the bug**
Clear description of the bug

**To Reproduce**
Steps to reproduce:
1. Step one
2. Step two
3. See error

**Expected behavior**
What should happen

**Environment**
- OS: [e.g., Ubuntu 22.04]
- Python version: [e.g., 3.11]
- Ollama version: [e.g., 0.1.0]
- Package version: [e.g., 0.1.0]

**Additional context**
Any other relevant information
```

### Feature Requests

Use the feature request template:

```markdown
**Feature Description**
Clear description of the feature

**Use Case**
Why is this feature needed?

**Proposed Solution**
How should it work?

**Alternatives Considered**
Other approaches considered

**Additional Context**
Any other relevant information
```

## Release Process

(For maintainers)

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Create release branch
4. Tag release
5. Build and publish to PyPI
6. Create GitHub release

## Questions?

If you have questions not covered here:
- Check existing documentation
- Search GitHub Issues
- Ask in GitHub Discussions
- Contact maintainers

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to Ollama-ADK Integration Platform!
