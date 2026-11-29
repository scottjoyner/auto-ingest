"""Hermetic tests for the pure JSON-object extraction helper.

``_extract_first_json_object`` pulls the first complete JSON object out of an
LLM response (which may be fenced in a markdown code block, wrapped in prose,
or contain nested objects and brace-like characters inside strings). It is a
string-in / string-or-None-out function: no file I/O, no Ollama, no network,
no Neo4j, no GPU. Everything below exercises that pure path only.
"""
from __future__ import annotations

import json

from auto_ingest.content.build_summaries import _extract_first_json_object


def test_plain_object():
    payload = '{"summary": "ok", "version": "1.0"}'
    assert _extract_first_json_object(payload) == payload


def test_surrounding_whitespace_is_ignored():
    assert _extract_first_json_object('  \n {"a": 1} \n ') == '{"a": 1}'


def test_nested_object_roundtrips_through_json_loads():
    text = 'Sure!\n{"a": {"b": [1, 2, {"c": 3}]}, "d": true}\nDone.'
    extracted = _extract_first_json_object(text)
    assert extracted == '{"a": {"b": [1, 2, {"c": 3}]}, "d": true}'
    assert json.loads(extracted) == {"a": {"b": [1, 2, {"c": 3}]}, "d": True}


def test_braces_inside_strings_do_not_open_or_close_objects():
    text = 'Result: {"pattern": "{not-an-object}", "close": "}"} trailing'
    extracted = _extract_first_json_object(text)
    assert extracted == '{"pattern": "{not-an-object}", "close": "}"}'
    assert json.loads(extracted) == {"pattern": "{not-an-object}", "close": "}"}


def test_escaped_quotes_inside_strings_are_respected():
    text = r'''pre {"quote": "say \"hi\"", "next": 2} post'''
    extracted = _extract_first_json_object(text)
    assert extracted == r'''{"quote": "say \"hi\"", "next": 2}'''
    assert json.loads(extracted) == {"quote": 'say "hi"', "next": 2}


def test_escaped_backslash_before_quote_does_not_break_string():
    # A literal backslash at the end of the value must not escape the closing
    # quote: the scanner tracks escape state one character at a time.
    text = r'''{"path": "C:\\", "ok": 1}'''
    extracted = _extract_first_json_object(text)
    assert json.loads(extracted) == {"path": "C:\\", "ok": 1}


def test_fenced_json_code_block():
    text = 'Here you go:\n```json\n{"summary": "fenced"}\n```\n'
    assert _extract_first_json_object(text) == '{"summary": "fenced"}'


def test_fenced_bare_code_block():
    text = '```\n{"summary": "bare fence"}\n```'
    assert _extract_first_json_object(text) == '{"summary": "bare fence"}'


def test_fenced_uppercase_json_language():
    text = '```JSON\n{"a": 1}\n```'
    assert _extract_first_json_object(text) == '{"a": 1}'


def test_non_json_fence_still_scans_for_object():
    text = '```text\n{"a": 1}\n```'
    assert _extract_first_json_object(text) == '{"a": 1}'


def test_leading_prose_before_object():
    assert _extract_first_json_object('The summary is: {"a": 1}') == '{"a": 1}'


def test_trailing_prose_after_object_is_not_included():
    assert _extract_first_json_object('{"a": 1} Hope that helps!') == '{"a": 1}'


def test_returns_first_when_multiple_objects_present():
    text = '{"first": 1}\n{"second": 2}'
    assert _extract_first_json_object(text) == '{"first": 1}'


def test_array_of_objects_returns_first_object():
    text = '[{"id": 1}, {"id": 2}]'
    assert _extract_first_json_object(text) == '{"id": 1}'


def test_no_object_returns_none():
    for text in ("", "   \n\t", "plain prose with no json",
                 "[1, 2, 3]", '"a bare string"', "null", "42"):
        assert _extract_first_json_object(text) is None, text


def test_unbalanced_object_returns_none():
    assert _extract_first_json_object('{"a": {"b": 1}') is None
    assert _extract_first_json_object('{"a": 1') is None


def test_unterminated_string_does_not_leak_a_partial_object():
    # The opening brace is inside a string, so no object ever starts.
    assert _extract_first_json_object('prefix "{" and no object') is None
