"""Evaluators that check the agent's output text."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema.exceptions import SchemaError, best_match
from jsonschema.validators import validator_for
from referencing import Registry

from agentlens.errors import UsageError
from agentlens.evaluators.base import DEFAULT_THRESHOLD, EvalContext, EvalResult, Evaluator
from agentlens.models import Case
from agentlens.serialize import to_jsonable


class ExactMatch(Evaluator):
    """Score 1.0 when the output equals ``expected.output``, otherwise 0.0.

    A string expectation is compared with the output text. Any other JSON value is compared
    with the parsed output, so key order does not matter.
    """

    required_field = "output"

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Compare the output with the expected value."""
        expected = ctx.expected["output"]
        if isinstance(expected, str):
            matched = ctx.output_text == expected
        else:
            matched = _as_json(ctx.output) == expected
        if matched:
            return self.score(1.0, "output matches the expected value")
        return self.score(
            0.0,
            "output differs from the expected value",
            {"expected": expected, "actual": ctx.output_text},
        )


class Contains(Evaluator):
    """Fraction of ``expected.contains`` keywords found in the output, ignoring case."""

    required_field = "contains"

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Count the expected keywords present in the output."""
        keywords = [str(k) for k in ctx.expected["contains"]]
        if not keywords:
            return self.skip("expected 'contains' list is empty")
        text = ctx.output_text.casefold()
        missing = [k for k in keywords if k.casefold() not in text]
        found = len(keywords) - len(missing)
        reason = f"found {found} of {len(keywords)} keywords"
        if missing:
            reason += "; missing: " + ", ".join(repr(k) for k in missing)
        return self.score(found / len(keywords), reason, {"missing": missing})


class Regex(Evaluator):
    """Score 1.0 when ``pattern`` is found anywhere in the output.

    Args:
        pattern: Regular expression, applied with ``re.search``.
        flags: Flags from the ``re`` module.
        name: Label used in reports.
        threshold: Pass threshold.

    Raises:
        UsageError: The pattern is not a valid regular expression.
    """

    def __init__(
        self,
        pattern: str,
        *,
        flags: int = 0,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        super().__init__(name=name, threshold=threshold)
        try:
            self.pattern = re.compile(pattern, flags)
        except re.error as exc:
            raise UsageError(f"Invalid regular expression {pattern!r}: {exc}. Fix it.") from exc

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Search the output for the pattern."""
        if self.pattern.search(ctx.output_text):
            return self.score(1.0, f"pattern {self.pattern.pattern!r} matched")
        return self.score(0.0, f"pattern {self.pattern.pattern!r} did not match")


class JsonSchemaValid(Evaluator):
    """Score 1.0 when the output parses as JSON and validates against a JSON Schema.

    Args:
        schema: Schema used for every case. When omitted, ``expected.schema`` is used.
        name: Label used in reports.
        threshold: Pass threshold.

    Remote ``$ref`` targets are never downloaded.
    """

    required_field = "schema"

    def __init__(
        self,
        schema: dict[str, Any] | None = None,
        *,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        super().__init__(name=name, threshold=threshold)
        self.schema = schema
        if schema is not None:
            try:
                validator_for(schema).check_schema(schema)
            except SchemaError as exc:
                raise UsageError(f"Invalid JSON Schema: {exc.message}. Fix the schema.") from exc

    def applies_to(self, case: Case) -> bool:
        """Every case applies when a schema was given to the constructor."""
        return self.schema is not None or super().applies_to(case)

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Parse the output and validate it."""
        schema = self.schema if self.schema is not None else ctx.expected["schema"]
        validator_class = validator_for(schema)
        try:
            validator_class.check_schema(schema)
        except SchemaError as exc:
            return self.error(f"the expected schema is invalid: {exc.message}")
        instance = ctx.output
        if isinstance(instance, str):
            try:
                instance = json.loads(instance)
            except json.JSONDecodeError as exc:
                return self.score(0.0, f"output is not valid JSON: {exc}")
        else:
            instance = to_jsonable(instance)
        validator = validator_class(schema, registry=Registry())
        problem = best_match(validator.iter_errors(instance))
        if problem is None:
            return self.score(1.0, "output matches the schema")
        path = "/".join(str(p) for p in problem.absolute_path) or "<root>"
        return self.score(
            0.0,
            f"schema validation failed at {path}: {problem.message}",
            {"path": path, "message": problem.message},
        )


def _as_json(output: Any) -> Any:
    if isinstance(output, str):
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return output
    return to_jsonable(output)
