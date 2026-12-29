from rag import build_chunks, embed_texts, save_index

if __name__ == "__main__":
    chunks = build_chunks()
    print(f"Loaded and chunked {len(chunks)} passages.")
    print("Sample chunks:")
    for chunk in chunks[:5]:
        location = f"page {chunk.page}" if chunk.page else "text file"
        print(f"- {chunk.chunk_id} | {chunk.source_file} | {location} | {chunk.text[:160]}...")
    vectors = embed_texts([c.text for c in chunks])
    save_index(chunks, vectors)
    print(f"Saved {len(chunks)} chunks and vectors to index/.")
