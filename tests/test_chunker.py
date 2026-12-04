from raginsight.chunker import fixed_chunks, sentence_chunks, chunk_document
from raginsight.config import PipelineConfig

TEXT = "One two three. Four five six seven. Eight nine. Ten eleven twelve thirteen fourteen."


def test_fixed_overlap():
    chunks = fixed_chunks(" ".join(str(i) for i in range(10)), size=4, overlap=2)
    assert chunks[0] == "0 1 2 3"
    assert chunks[1] == "2 3 4 5"
    assert chunks[-1].endswith("9")


def test_sentence_chunks_keep_sentences_whole():
    for c in sentence_chunks(TEXT, size=6, overlap_sents=0):
        assert c.endswith(".")


def test_sentence_overlap_not_redundant():
    chunks = sentence_chunks("A b c. D e. F g h i. J.", size=4, overlap_sents=1)
    for a, b in zip(chunks, chunks[1:]):
        assert a not in b   # no chunk fully swallowed by the next


def test_chunk_ids_are_stable():
    cfg = PipelineConfig(chunker="fixed", chunk_size=5, overlap=1)
    chunks = chunk_document("d0001", TEXT, cfg)
    assert chunks[0]["chunk_id"] == "d0001_c0"
    assert all(c["doc_id"] == "d0001" for c in chunks)
