# Decision: stream the unchanged v3 replay comparison

The v3 paired replay comparator originally expanded both complete corpora into
in-memory root-to-hash indexes. It canonicalized each portable and forensic
projection through JSON before comparing hashes. On the fresh `75508` pair,
that exact implementation took 11 minutes 45 seconds and 172 MB RSS.

The replacement merge-walks the two already ordered `(stage, frame)` streams.
It still validates every shard and root, decodes every instantiated portable
object, compares every shared physical projection and action witness, counts
both one-sided root sets and action-change sets, and retains the same bounded
counterexamples. Repository/schema identity fixes decoded field types, so
direct structural equality preserves the former exact canonical comparison.
It keeps no complete root index and does not sample.

The three focused comparator tests passed. More importantly, rerunning the
complete fresh `75508` pair produced a byte-for-byte identical v3 result:

```text
061562e41947c6e305a2af91e2fef2e62a75d4c70f740aeb16c249d746758311
```

Runtime fell to 7 minutes 20 seconds and peak RSS to 35 MB. The schema,
thresholds, positive physical projection, evidence, and pass decision are
unchanged. This is an acquisition-loop efficiency change, not a new gate.
