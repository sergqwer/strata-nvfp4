"""NemoChonk-Nano-95B-A7B's output parser: nemochonk_dialect's typed chunks -> frontend Events.

After upstream Strata's frontend.NemochonkOutputParser (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors), rewritten for this fork:
the calls do not pass through the XML form, and `state` says "reasoning" inside `[THINK]`, so the server's budgets, loop check and token
counts read it as they read OutputParser."""
from __future__ import annotations

import json

from serve import nemochonk_dialect as D
from serve.frontend import Event, OutputParser, ToolCall


class NemochonkOutputParser(OutputParser):
    """OutputParser gives the declared-tool rules (schemas, aliases, _callable); the text itself is read by the dialect."""
    _dialect = None                      # (the base constructor sets state and buf before it exists)

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=recover,
                         declared_only=declared_only, deferred=deferred)
        self._dialect = D.NemochonkDialect(stream_args=True)
        self._live: ToolCall | None = None           # the call being written, when its tool may be called
        self._after_call = False                     # white space between or after calls is not an answer

    # ---- what serve reads between tokens
    @property
    def state(self) -> str:
        d = self._dialect
        return "content" if d is None or d.state == "text" else "reasoning" if d.in_think else "call"

    @state.setter
    def state(self, _value):
        pass

    @property
    def buf(self) -> str:
        return self._dialect.buf if self._dialect is not None else ""

    @buf.setter
    def buf(self, _value):
        pass

    @property
    def clean(self) -> bool:
        return not self.buf and self.state != "call"

    def literal_context(self, example: bool = False) -> str | None:
        return None                                  # </s> always ends the turn

    def example_place(self) -> bool:
        return False

    # ---- the stream
    def feed(self, delta: str) -> list[Event]:
        return self._events(self._dialect.feed_channels(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._events(self._dialect.feed_channels("", final=True, reason=reason))
        self._live = None                            # announced and not finished: stays unfinished (#211)
        return out

    def _open(self, raw: str) -> ToolCall | None:
        name = self.aliases.get(raw, raw)
        return ToolCall(name=name, arguments={}) if self._callable(raw) or self._callable(name) else None

    def _text(self, text: str) -> list[Event]:
        if self._after_call and not text.strip():
            return []
        self._after_call = False
        return [Event("content", text)]

    def _events(self, chunks) -> list[Event]:
        out: list[Event] = []
        for kind, chunk in chunks:
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif kind == "content":
                out += self._text(chunk)
            elif kind == "call_open":
                self._live = self._open(chunk)
                if self._live is not None and self.stream_tools:
                    out.append(Event("tool_start", call=self._live))
            elif kind == "call_args":
                if self._live is not None and self.stream_tools:
                    out.append(Event("tool_args", chunk, call=self._live))
            elif kind == "call_done":
                out += self._done(*chunk)
            elif kind == "call_abort":               # not JSON, or cut: never run; as text unless it was announced
                if self._live is None or not self.stream_tools:
                    out += self._text(chunk)
                self._live = None
        return out

    def _done(self, raw: str, args: str) -> list[Event]:
        out, live, self._live = [], self._live, None
        if live is None:
            live = self._open(raw)                   # a call that came whole (no arguments, the array form)
            if live is None:                         # not a declared tool: text, and the server counts it
                self.unread += 1
                if len(self.unread_names) < 5:
                    self.unread_names.append(raw[:80])
                return self._text(D.CALLS + raw + D.ARGS + args)
            if self.stream_tools:
                out += [Event("tool_start", call=live), Event("tool_args", args, call=live)]
        live.arguments = json.loads(args)
        self._after_call = True
        return out + [Event("tool_call", call=live)]
