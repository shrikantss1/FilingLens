from types import SimpleNamespace

from filinglens import rag


def chunks():
    return [rag.Chunk(1, 0.9, "3M 10k 2018, pages 46-47", "| Capex | (1,577) |\n", "3M_2018_10K"),
            rag.Chunk(2, 0.5, "3M 10k 2018, page 60", "Cash flow statement", "3M_2018_10K")]


def test_context_numbers_and_labels_each_chunk():
    context = rag.build_context(chunks())
    assert context.startswith("[1] 3M 10k 2018, pages 46-47\n| Capex | (1,577) |")
    assert "\n\n[2] 3M 10k 2018, page 60\nCash flow statement" in context


def test_messages_have_the_rules_the_context_and_the_question():
    system, user = rag.build_messages("What was 3M capex?", chunks())
    assert system["role"] == "system" and "ONLY" in system["content"]
    assert user["role"] == "user"
    assert "[1] 3M 10k 2018" in user["content"]
    assert user["content"].endswith("Question: What was 3M capex?")


class FakeLLM:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages):
        self.calls.append((model, messages))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="1,577 [1]"))],
                               usage=SimpleNamespace(prompt_tokens=120, completion_tokens=5))


class FakeRetriever:
    def __init__(self, found):
        self.found = found

    def retrieve(self, question, **kwargs):
        return rag.Retrieval(chunks() if self.found else [], "filter {'companies': ['3M']}")


def test_generate_returns_text_and_usage():
    llm = FakeLLM()
    text, usage = rag.generate(llm, [{"role": "user", "content": "hi"}], model="some-model")
    assert text == "1,577 [1]" and usage == {"prompt": 120, "completion": 5}
    assert llm.calls[0][0] == "some-model"


def test_answer_calls_the_model_with_the_retrieved_context():
    llm = FakeLLM()
    result = rag.answer(FakeRetriever(True), llm, "What was 3M capex?", model="m")
    assert result.text == "1,577 [1]" and len(llm.calls) == 1
    assert "(1,577)" in llm.calls[0][1][1]["content"]


def test_answer_does_not_call_the_model_when_nothing_is_retrieved():
    llm = FakeLLM()
    result = rag.answer(FakeRetriever(False), llm, "What was 3M capex?", model="m")
    assert llm.calls == [] and "no answer was generated" in result.text
