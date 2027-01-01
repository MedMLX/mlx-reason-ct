"""Tool requests reach the caller as checked calls, in the checkpoint's native syntax."""

import json

import pytest

from mlx_reason_ct._payloads import JsonValue
from mlx_reason_ct.response import prepare_response
from mlx_reason_ct.tool_calls import ToolCallError, parse_tool_calls, tool_call_choices

TOOLS: list[dict[str, JsonValue]] = [
    {
        "type": "function",
        "function": {
            "name": "detect_nodules",
            "description": "Detect lung nodules.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "segment_organ",
            "description": "Segment an organ.",
            "parameters": {
                "type": "object",
                "properties": {
                    "organ": {"type": "string", "enum": ["liver", "left lung"]},
                    "margin_mm": {"type": "number"},
                    "options": {"type": "object"},
                    "label": {"type": "string"},
                    "contrast": {"type": "boolean"},
                    "phase": {"type": "null"},
                    "flag": {"enum": [False, None]},
                },
                "required": ["organ"],
            },
        },
    },
]
LIVER = "<tool_call>\n<function=segment_organ>\n<parameter=organ>\nliver\n</parameter>\n"


def one_parameter_tool(schema: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    """Return a ``set_value`` tool whose only parameter, ``value``, has ``schema``."""
    return [
        {
            "type": "function",
            "function": {
                "name": "set_value",
                "parameters": {"type": "object", "properties": {"value": schema}},
            },
        }
    ]


def one_parameter_call(raw: str) -> str:
    """Return a ``set_value`` call with ``raw`` as its parameter text."""
    return (
        "<tool_call>\n<function=set_value>\n<parameter=value>\n"
        f"{raw}\n</parameter>\n</function>\n</tool_call>"
    )


def response(text: str) -> dict[str, object]:
    _, content, _ = prepare_response(text, {"terminated_by_eos": True}, tools=TOOLS)
    record: dict[str, object] = json.loads(content)
    return record


ANSWERS: list[tuple[str, list[dict[str, object]]]] = [
    ("No focal liver lesion.", []),
    (
        "<tool_call>\n<function=detect_nodules>\n</function>\n</tool_call>",
        [{"name": "detect_nodules", "arguments": {}}],
    ),
    (
        # Prose may precede a call; a number is read as JSON and a string kept raw,
        # including its inner line break.
        "Measuring.\n\n" + LIVER + "<parameter=margin_mm>\n2.5\n</parameter>\n"
        "<parameter=label>\nsegment IV\nand VIII\n</parameter>\n</function>\n</tool_call>",
        [
            {
                "name": "segment_organ",
                "arguments": {
                    "organ": "liver",
                    "margin_mm": 2.5,
                    "label": "segment IV\nand VIII",
                },
            }
        ],
    ),
    (
        "<tool_call>\n<function=detect_nodules>\n</function>\n</tool_call>\n"
        + LIVER
        + "</function>\n</tool_call>",
        [
            {"name": "detect_nodules", "arguments": {}},
            {"name": "segment_organ", "arguments": {"organ": "liver"}},
        ],
    ),
]


@pytest.mark.parametrize(
    ("text", "calls"),
    ANSWERS,
    ids=["prose", "no-arguments", "typed-arguments", "two-calls"],
)
def test_response_lists_the_requested_calls(
    text: str, calls: list[dict[str, object]]
) -> None:
    record = response(text)
    assert record["tool_calls"] == calls
    assert "tool_call_error" not in record


@pytest.mark.parametrize(
    "text",
    [
        LIVER + "</function>",
        LIVER + "</function>\n</tool_call>\nThe liver is enlarged.",
        "<tool_call>\n<function=delete_scan>\n</function>\n</tool_call>",
        "<tool_call>\n<function=segment_organ>\n</function>\n</tool_call>",
        "<tool_call>\n<function=segment_organ>\n<parameter=organ>\nspleen\n</parameter>\n"
        "</function>\n</tool_call>",
        LIVER + "<parameter=margin_mm>\nwide\n</parameter>\n</function>\n</tool_call>",
        LIVER + "<parameter=path>\n/etc/passwd\n</parameter>\n</function>\n</tool_call>",
        LIVER + "<parameter=organ>\nleft lung\n</parameter>\n</function>\n</tool_call>",
    ],
    ids=[
        "unclosed",
        "text-after-call",
        "undeclared-tool",
        "missing-required",
        "outside-enum",
        "wrong-type",
        "undeclared-parameter",
        "repeated-parameter",
    ],
)
def test_unusable_tool_markup_is_reported_instead_of_returned_as_a_call(text: str) -> None:
    record = response(text)
    assert record["tool_calls"] == []
    assert isinstance(record["tool_call_error"], str)
    # The answer text stays available for the caller's own feedback to the model.
    assert record["report"] == text


def test_required_tool_choice_offers_each_enumerated_call_in_native_syntax() -> None:
    # The bytes the pinned chat template renders for a call; decoding is constrained
    # to them and tool_history replays them.
    assert tool_call_choices(TOOLS) == [
        "<tool_call>\n<function=detect_nodules>\n</function>\n</tool_call>",
        "<tool_call>\n<function=segment_organ>\n<parameter=organ>\nliver\n</parameter>\n"
        "</function>\n</tool_call>",
        "<tool_call>\n<function=segment_organ>\n<parameter=organ>\nleft lung\n</parameter>\n"
        "</function>\n</tool_call>",
    ]


@pytest.mark.parametrize("bad_number", ["NaN", "Infinity", "-Infinity", "1e309"])
def test_numeric_parameters_reject_nonfinite_json_constants(bad_number: str) -> None:
    text = (
        "<tool_call>\n<function=segment_organ>\n"
        "<parameter=organ>\nliver\n</parameter>\n"
        f"<parameter=margin_mm>\n{bad_number}\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    with pytest.raises(ToolCallError, match="JSON number"):
        parse_tool_calls(text, TOOLS)


@pytest.mark.parametrize(
    ("key", "raw", "expected"),
    [
        ("contrast", "True", True), ("contrast", "False", False), ("contrast", "true", True),
        ("phase", "None", None), ("phase", "null", None), ("flag", "False", False),
        ("flag", "None", None), ("label", "None", "None"),
    ],
)
def test_tool_scalars_accept_template_and_json_spellings(
    key: str, raw: str, expected: object,
) -> None:
    text = LIVER + f"<parameter={key}>\n{raw}\n</parameter>\n</function>\n</tool_call>"
    _, calls = parse_tool_calls(text, TOOLS)
    assert calls[0]["arguments"][key] == expected


def test_nonfinite_nested_tool_argument_is_rejected() -> None:
    text = LIVER + '<parameter=options>{"sizes":[0,-1e309]}</parameter></function></tool_call>'
    with pytest.raises(ToolCallError, match="JSON object"):
        parse_tool_calls(text, TOOLS)


def test_enum_matching_separates_booleans_from_numbers_and_supports_untyped_enums() -> None:
    enum_tools: list[dict[str, JsonValue]] = [
        {
            "type": "function",
            "function": {
                "name": "set_level",
                "parameters": {
                    "type": "object",
                    "properties": {"level": {"enum": [0, 1]}},
                    "required": ["level"],
                },
            },
        }
    ]
    _, calls = parse_tool_calls(
        "<tool_call>\n<function=set_level>\n<parameter=level>\n1\n</parameter>\n"
        "</function>\n</tool_call>",
        enum_tools,
    )
    assert calls == [{"name": "set_level", "arguments": {"level": 1}}]
    for raw in ("true", "false", "2"):
        with pytest.raises(ToolCallError, match="must be one of"):
            parse_tool_calls(
                f"<tool_call>\n<function=set_level>\n<parameter=level>\n{raw}\n</parameter>\n"
                "</function>\n</tool_call>",
                enum_tools,
            )


@pytest.mark.parametrize("invalid", ['{"levels":[true,0]}', '{"levels":[1,false]}'])
def test_nested_enum_values_distinguish_booleans_from_numbers(invalid: str) -> None:
    tools: list[dict[str, JsonValue]] = [
        {
            "type": "function",
            "function": {
                "name": "configure",
                "parameters": {
                    "type": "object",
                    "properties": {"options": {"type": "object", "enum": [{"levels": [1, 0]}]}},
                },
            },
        }
    ]
    prefix = "<tool_call><function=configure><parameter=options>"
    suffix = "</parameter></function></tool_call>"
    with pytest.raises(ToolCallError, match="must be one of"):
        parse_tool_calls(prefix + invalid + suffix, tools)

    # JSON treats equivalent integer and float spellings as the same number.
    _, calls = parse_tool_calls(prefix + '{"levels":[1.0,0]}' + suffix, tools)
    assert calls[0]["arguments"]["options"] == {"levels": [1.0, 0]}


@pytest.mark.parametrize(
    ("raw", "value"), [("4", 4), ("None", None), ("null", None)]
)
def test_a_list_of_types_converts_to_a_declared_type(raw: str, value: JsonValue) -> None:
    tools = one_parameter_tool({"type": ["integer", "null"]})
    _, calls = parse_tool_calls(one_parameter_call(raw), tools)
    assert calls[0]["arguments"] == {"value": value}


@pytest.mark.parametrize("raw", ["four", "4.5", "true", '"4"'])
def test_a_list_of_types_rejects_other_values(raw: str) -> None:
    tools = one_parameter_tool({"type": ["integer", "null"]})
    with pytest.raises(ToolCallError, match="must be a JSON integer or null"):
        parse_tool_calls(one_parameter_call(raw), tools)


def test_a_list_of_types_with_string_keeps_other_text() -> None:
    tools = one_parameter_tool({"type": ["string", "integer"]})
    values = [
        parse_tool_calls(one_parameter_call(raw), tools)[1][0]["arguments"]["value"]
        for raw in ("4", "left lung", "4.5")
    ]
    assert values == [4, "left lung", "4.5"]


@pytest.mark.parametrize("value", ['{"dose": 1, "dose": 2}', '{"scan": {"id": 1, "id": 1}}'])
def test_repeated_object_key_is_refused(value: str) -> None:
    with pytest.raises(ToolCallError, match="must be a JSON object"):
        parse_tool_calls(one_parameter_call(value), one_parameter_tool({"type": "object"}))


@pytest.mark.parametrize(
    "text",
    [
        # Nesting past the JSON decoder's limit.
        one_parameter_call("[" * 100_000),
        # A parameter outside any call.
        "<parameter=value>\n4\n</parameter>",
        # Half of a surrogate pair.
        one_parameter_call('["\\ud800"]'),
    ],
    ids=["deep-nesting", "bare-parameter", "lone-surrogate"],
)
def test_malformed_markup_keeps_the_answer_and_reports_the_error(text: str) -> None:
    tools = one_parameter_tool({"type": "array"})
    _, content, _ = prepare_response(
        "No focal lesion.\n" + text, {"terminated_by_eos": True}, tools=tools
    )
    record = json.loads(content)
    assert record["report"].startswith("No focal lesion.")
    assert record["tool_calls"] == []
    assert record["tool_call_error"]


def test_tool_call_choices_caps_combinatorial_enumeration() -> None:
    flags: dict[str, JsonValue] = {f"f{i}": {"type": "boolean"} for i in range(7)}
    wide_tools: list[dict[str, JsonValue]] = [
        {
            "type": "function",
            "function": {
                "name": "configure",
                "parameters": {
                    "type": "object",
                    "properties": flags,
                    "required": list(flags),
                },
            },
        }
    ]
    with pytest.raises(ToolCallError, match="64-choice limit"):
        tool_call_choices(wide_tools)
