"""Continuation only after EOS in a tool call already emitted to the client."""
import threading
import unittest

from serve.server import ByteTokenizer, MockEngine, Service

TOOLS = [{"name": "test_tool", "parameters": {"type": "object", "properties": {"value": {"type": "string"}}}}]
PREFIX = "<tool_call>\n<function=test_tool>\n<parameter=value>\n"
SUFFIX = "probe\n</parameter>\n</function>\n</tool_call>"
CALL = PREFIX + SUFFIX


class RecordingEngine(MockEngine):
    def __init__(self, tok, scripts):
        super().__init__(tok, scripts, max_context=100000)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class ToolCallContinuation(unittest.TestCase):
    def run_reply(self, scripts, enabled=True, cap=2048, sampling=None, thinking=False):
        tok = ByteTokenizer()
        engine = RecordingEngine(tok, scripts)
        svc = Service(engine, tok, None)
        svc.tool_call_recovery = True
        svc.reasoning_close_retry = True
        svc.tool_call_continuation = enabled
        events = list(svc.run(tok.encode("Probe"), thinking, TOOLS, cap, sampling or {}, threading.Event()))
        return svc, engine, events

    def test_plain_text_is_never_converted_to_a_tool(self):
        for text in ("I will now write the file.", "\u73b0\u5728\u5199\u6587\u4ef6\u3002", "Done."):
            with self.subTest(text=text):
                svc, engine, events = self.run_reply([text, CALL])
                self.assertEqual(len(engine.prompts), 1)
                self.assertEqual("".join(e.text for kind, e in events if kind == "event" and e.kind == "content"), text)
                self.assertFalse(any(e.call for kind, e in events if kind == "event"))
                self.assertEqual(events[-1][1]["finish"], "stop")
                tr = svc.history[-1]["termination"]
                self.assertIn(tr["stop_token_id"], svc.stop_ids)
                self.assertFalse(tr["stop_sequence_matched"])
                self.assertEqual(tr["open_tool_calls"], 0)

    def test_unfinished_call_continues_the_same_id_and_prefix(self):
        svc, engine, events = self.run_reply([PREFIX, SUFFIX], sampling={"stop": ["unused stop string"]})
        started = [e.call for kind, e in events if kind == "event" and e.kind == "tool_start"]
        calls = [e.call for kind, e in events if kind == "event" and e.kind == "tool_call"]
        self.assertEqual(len(started), 1)
        self.assertEqual([(c.id, c.name, c.arguments) for c in calls],
                         [(started[0].id, "test_tool", {"value": "probe"})])
        self.assertEqual(engine.prompts[1], engine.prompts[0] + svc.tok.encode(PREFIX))
        self.assertEqual(svc.history[-1]["tool_call_continuation"], "unfinished_call")

    def test_completed_calls_do_not_continue(self):
        for text, thinking in ((CALL, False), (CALL.removesuffix("\n</tool_call>"), False), (CALL, True)):
            with self.subTest(text=text, thinking=thinking):
                svc, engine, events = self.run_reply([text, CALL], thinking=thinking)
                self.assertEqual(len(engine.prompts), 1)
                self.assertEqual(len([e for k, e in events if k == "event" and e.kind == "tool_call"]), 1)
                self.assertIsNone(svc.history[-1]["tool_call_continuation"])

    def test_retry_cannot_repeat_or_exceed_the_output_limit(self):
        for scripts, options, attempts in (([PREFIX, "", SUFFIX], {}, 2),
                                           ([PREFIX, SUFFIX], {"cap": len(PREFIX)}, 1),
                                           ([PREFIX, SUFFIX], {"enabled": False}, 1)):
            with self.subTest(options=options, attempts=attempts):
                svc, engine, events = self.run_reply(scripts, **options)
                self.assertEqual(len(engine.prompts), attempts)
                self.assertFalse(any(k == "event" and e.kind == "tool_call" for k, e in events))
                if options.get("enabled", True):
                    self.assertEqual(events[-1][1]["finish"], "length")

    def test_stop_sequence_is_distinct_from_engine_eos(self):
        svc, engine, events = self.run_reply(["Before a stop marker", CALL], sampling={"stop": ["a stop"]})
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(events[-1][1]["finish"], "stop")
        tr = svc.history[-1]["termination"]
        self.assertIsNone(tr["stop_token_id"])
        self.assertTrue(tr["stop_sequence_matched"])
