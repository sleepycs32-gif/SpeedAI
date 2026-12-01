from speedai.storage import ConversationStore


def test_conversation_store_round_trip(tmp_path) -> None:
    store = ConversationStore(tmp_path / "speedai.sqlite3")
    conversation_id = store.create_conversation("First local chat", "model.gguf")
    store.save_message(conversation_id, "user", "Hello")
    store.save_message(conversation_id, "assistant", "Hi there")

    summaries = store.list_conversations()
    assert summaries[0].title == "First local chat"
    assert summaries[0].model_path == "model.gguf"
    assert store.get_messages(conversation_id) == [("user", "Hello"), ("assistant", "Hi there")]
