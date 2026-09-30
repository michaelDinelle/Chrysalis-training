import { expect, test } from "bun:test";
import { events } from "./web/sse.ts";

const stream = (chunks: Uint8Array[]) => new ReadableStream<Uint8Array>({
  start(c) {
    for (const x of chunks) c.enqueue(x);
    c.close();
  },
});

async function all(body: ReadableStream<Uint8Array>) {
  const got: string[] = [];
  for await (const e of events(body)) got.push(e);
  return got;
}

test("events arrive whole however the bytes are split, even inside a multi-byte character", async () => {
  const bytes = new TextEncoder().encode('data: {"text": "a"}\n\ndata: {"text": "é"}\n\ndata: [DONE]\n\n');
  const at = bytes.indexOf(0xc3) + 1; // between the two bytes of "é"
  expect(await all(stream([bytes.slice(0, 7), bytes.slice(7, at), bytes.slice(at, at + 1), bytes.slice(at + 1)])))
    .toEqual(['{"text": "a"}', '{"text": "é"}', "[DONE]"]);
});

test("comment lines are skipped and multi-line data is joined", async () => {
  const enc = new TextEncoder();
  expect(await all(stream([enc.encode(": keep-alive\n\n"), enc.encode("data: one\ndata: two\n\n")]))).toEqual(["one\ntwo"]);
});
