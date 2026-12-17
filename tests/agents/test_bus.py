"""Tests for src.agents.bus.MessageBus."""

from comet_agents.agents.bus import Message, MessageBus


class TestMessageBus:
    def setup_method(self):
        self.bus = MessageBus()

    # ------------------------------------------------------------------
    # subscribe / unsubscribe
    # ------------------------------------------------------------------

    def test_subscribe_sync_handler(self):
        received = []
        self.bus.subscribe("t", lambda m: received.append(m.payload))
        self.bus.publish("t", "hi")
        assert received == ["hi"]

    def test_subscribe_returns_unsubscribe_callable(self):
        received = []
        unsub = self.bus.subscribe("t", lambda m: received.append(m))
        unsub()
        self.bus.publish("t", "payload")
        assert received == []

    def test_unsubscribe_sync_removes_handler(self):
        received = []

        def handler(m):
            received.append(m)

        self.bus.subscribe("t", handler)
        result = self.bus.unsubscribe("t", handler)
        assert result is True
        self.bus.publish("t", "x")
        assert received == []

    def test_unsubscribe_returns_false_for_missing_handler(self):
        assert self.bus.unsubscribe("t", lambda m: None) is False

    def test_unsubscribe_async_handler(self):
        async def ah(m):
            pass

        self.bus.subscribe("t", ah)
        assert self.bus.unsubscribe("t", ah) is True

    def test_unsubscribe_async_returns_false_for_missing(self):
        async def ah(m):
            pass

        assert self.bus.unsubscribe("t", ah) is False

    # ------------------------------------------------------------------
    # publish (sync-only)
    # ------------------------------------------------------------------

    def test_publish_returns_handler_count(self):
        self.bus.subscribe("t", lambda m: None)
        self.bus.subscribe("t", lambda m: None)
        assert self.bus.publish("t", "x") == 2

    def test_publish_returns_zero_with_no_handlers(self):
        assert self.bus.publish("empty", "payload") == 0

    def test_publish_does_not_invoke_async_handlers(self):
        results = []

        async def ah(m):
            results.append(m)

        self.bus.subscribe("t", ah)
        self.bus.publish("t", "payload")
        assert results == []

    def test_publish_message_fields(self):
        received: list[Message] = []
        self.bus.subscribe("t", lambda m: received.append(m))
        self.bus.publish("t", 42, sender_id="s1")

        msg = received[0]
        assert msg.topic == "t"
        assert msg.payload == 42
        assert msg.sender_id == "s1"
        assert msg.message_id is not None
        assert msg.timestamp is not None

    def test_publish_multiple_handlers_all_called(self):
        results = []
        self.bus.subscribe("t", lambda m: results.append("a"))
        self.bus.subscribe("t", lambda m: results.append("b"))
        self.bus.publish("t", None)
        assert sorted(results) == ["a", "b"]

    # ------------------------------------------------------------------
    # apublish (sync + async)
    # ------------------------------------------------------------------

    async def test_apublish_calls_sync_handlers(self):
        results = []
        self.bus.subscribe("t", lambda m: results.append(m.payload))
        count = await self.bus.apublish("t", "val")
        assert count == 1
        assert results == ["val"]

    async def test_apublish_calls_async_handlers(self):
        results = []

        async def ah(m):
            results.append(m.payload)

        self.bus.subscribe("t", ah)
        count = await self.bus.apublish("t", "val")
        assert count == 1
        assert results == ["val"]

    async def test_apublish_calls_both_handler_types(self):
        sync_results = []
        async_results = []
        self.bus.subscribe("t", lambda m: sync_results.append(m.payload))

        async def ah(m):
            async_results.append(m.payload)

        self.bus.subscribe("t", ah)
        count = await self.bus.apublish("t", "x")
        assert count == 2
        assert sync_results == ["x"]
        assert async_results == ["x"]

    async def test_apublish_returns_zero_with_no_handlers(self):
        assert await self.bus.apublish("nobody", "x") == 0

    # ------------------------------------------------------------------
    # send / asend (point-to-point)
    # ------------------------------------------------------------------

    def test_send_routes_via_direct_topic(self):
        received = []
        self.bus.subscribe("__direct__:agent1", lambda m: received.append(m.payload))
        count = self.bus.send("agent1", "hello")
        assert count == 1
        assert received == ["hello"]

    async def test_asend_routes_via_direct_topic(self):
        received = []

        async def ah(m):
            received.append(m.payload)

        self.bus.subscribe("__direct__:agent2", ah)
        count = await self.bus.asend("agent2", "hi")
        assert count == 1
        assert received == ["hi"]

    # ------------------------------------------------------------------
    # clear_topic / list_topics
    # ------------------------------------------------------------------

    def test_clear_topic_removes_sync_and_async_handlers(self):
        received = []

        async def ah(m):
            received.append(m)

        self.bus.subscribe("t", lambda m: received.append(m))
        self.bus.subscribe("t", ah)
        self.bus.clear_topic("t")
        self.bus.publish("t", "x")
        assert received == []

    def test_list_topics_returns_sorted_unique_topics(self):
        self.bus.subscribe("b", lambda m: None)
        self.bus.subscribe("a", lambda m: None)

        async def ah(m):
            pass

        self.bus.subscribe("c", ah)
        assert self.bus.list_topics() == ["a", "b", "c"]

    def test_list_topics_deduplicates_sync_async_same_topic(self):
        self.bus.subscribe("t", lambda m: None)

        async def ah(m):
            pass

        self.bus.subscribe("t", ah)
        assert self.bus.list_topics().count("t") == 1
