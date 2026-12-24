

import hashlib
import json
from io import BytesIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="مدرس شخصی اسناد", page_icon="📚")
st.title("📚 مدرس شخصی اسناد")
st.write(
    "کتاب‌ها و جزوه‌های خود (PDF) را بارگذاری کنید تا خلاصه و فلش‌کارت "
    "ساخته شود، آزمون گرفته شود و دربارهٔ محتوای اسناد گفت‌وگو کنید."
)

llm = ChatNVIDIA(model="minimaxai/minimax-m3.1-flash", temperature=0.3)

SUMMARY_PROMPT = PromptTemplate.from_template(
    "متن زیر را به زبان فارسی، روان و به‌صورت یک خلاصهٔ منسجم بنویس:\n\n{text}\n\nخلاصه:"
)

def files_key(files) -> str:
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.getvalue())
    return digest.hexdigest()


def process_files(files):
    all_docs = []
    for file in files:
        reader = PdfReader(BytesIO(file.getvalue()))
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                all_docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": file.name, "page": page_num + 1},
                    )
                )

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)

    chunks_by_file = {}
    for chunk in chunks:
        chunks_by_file.setdefault(chunk.metadata["source"], []).append(chunk)

    vectorstore = FAISS.from_documents(chunks, NVIDIAEmbeddings(model="nvidia/nemotron-3.5-embed-1b"))
    return chunks, chunks_by_file, build_qa_chain(vectorstore)


def build_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "پرسش آخر کاربر را با توجه به تاریخچهٔ گفت‌وگو به‌صورت یک پرسش "
                "مستقل و کامل بازنویسی کن. فقط خود پرسش بازنویسی‌شده را برگردان.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "به زبان فارسی و فقط بر اساس بخش‌های اسناد که در ادامه می‌آید "
                "به پرسش پاسخ بده. اگر پاسخ در این بخش‌ها نیست، کوتاه بگو که در "
                "اسناد به آن اشاره نشده است.\n\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    stuff_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, stuff_chain)


def summarize_chunks(chunks) -> str:
    if len(chunks) <= 6:
        chain = load_summarize_chain(llm, chain_type="stuff", prompt=SUMMARY_PROMPT)
    else:
        chain = load_summarize_chain(
            llm,
            chain_type="map_reduce",
            map_prompt=SUMMARY_PROMPT,
            combine_prompt=SUMMARY_PROMPT,
        )
    return chain.invoke({"input_documents": chunks})["output_text"]


def generation_context() -> str:
    if st.session_state.overall_summary:
        return st.session_state.overall_summary[:12000]
    if st.session_state.file_summaries:
        return "\n\n".join(st.session_state.file_summaries.values())[:12000]
    return "\n".join(c.page_content for c in st.session_state.chunks)[:12000]


def parse_json_list(raw: str) -> list:
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return []


FLASHCARD_PROMPT = ChatPromptTemplate.from_template(
    """از مطالب آموزشی زیر {num_cards} فلش‌کارت به زبان فارسی بساز.
فقط یک فهرست JSON برگردان و هیچ متن اضافه‌ای ننویس. قالب دقیق خروجی:
[{{"front": "پرسش کوتاه یا اصطلاح", "back": "پاسخ یا تعریف"}}]

مطالب آموزشی:
{text}"""
)

QUIZ_PROMPT = ChatPromptTemplate.from_template(
    """از مطالب آموزشی زیر {num_questions} سؤال چهارگزینه‌ای به زبان فارسی بساز.
فقط یک فهرست JSON برگردان و هیچ متن اضافه‌ای ننویس. قالب دقیق خروجی:
[{{"question": "...", "options": ["...", "...", "...", "..."],
   "answer": 0, "explanation": "..."}}]
مقدار "answer" شمارهٔ گزینهٔ درست (۰ تا ۳) است.

مطالب آموزشی:
{text}"""
)


def generate_flashcards(num_cards: int) -> list:
    chain = FLASHCARD_PROMPT | llm | StrOutputParser()
    for _ in range(2):
        try:
            raw = chain.invoke({"num_cards": num_cards, "text": generation_context()})
        except Exception:
            continue
        cards = [c for c in parse_json_list(raw) if c.get("front") and c.get("back")]
        if cards:
            return cards
    return []


def generate_quiz(num_questions: int) -> list:
    chain = QUIZ_PROMPT | llm | StrOutputParser()
    for _ in range(2):
        try:
            raw = chain.invoke({"num_questions": num_questions, "text": generation_context()})
        except Exception:
            continue
        quiz = [q for q in parse_json_list(raw) if len(q.get("options", [])) == 4]
        if quiz:
            return quiz
    return []


with st.sidebar:
    st.header("اسناد")
    uploaded = st.file_uploader(
        "بارگذاری فایل‌های PDF", type="pdf", accept_multiple_files=True
    )
    process = st.button("پردازش اسناد")

    if st.session_state.get("progress"):
        st.divider()
        st.header("پیشرفت")
        progress = st.session_state.progress
        percents = [p["percent"] for p in progress]
        st.write(f"تعداد تلاش‌ها: {len(progress)}")
        st.write(f"آخرین نمره: {percents[-1]:.0f}٪")
        st.write(f"بهترین نمره: {max(percents):.0f}٪")
        st.write(f"میانگین نمره‌ها: {sum(percents) / len(percents):.0f}٪")

if process and uploaded:
    key = files_key(uploaded)
    if key != st.session_state.get("files_key"):
        with st.spinner("در حال خواندن اسناد و ساخت نمایه..."):
            chunks, chunks_by_file, qa_chain = process_files(uploaded)
        st.session_state.update(
            files_key=key,
            file_names=[f.name for f in uploaded],
            chunks=chunks,
            chunks_by_file=chunks_by_file,
            qa_chain=qa_chain,
            chat_history=[],
            file_summaries={},
            overall_summary=None,
            flashcards=None,
            quiz=None,
        )
        if "progress" not in st.session_state:
            st.session_state.progress = []

if "qa_chain" not in st.session_state:
    st.info("یک یا چند فایل PDF در نوار کناری بارگذاری کنید و دکمهٔ «پردازش اسناد» را بزنید تا شروع شود.")
    st.stop()

st.caption(
    "اسناد: " + "، ".join(st.session_state.file_names)
    + f" · تعداد قطعه‌ها: {len(st.session_state.chunks)}"
)

tab_summary, tab_cards, tab_quiz, tab_chat = st.tabs(
    ["📝 خلاصه", "🃏 فلش‌کارت", "🧪 آزمون", "💬 پرسش و پاسخ"]
)

with tab_summary:
    if st.button("ساخت خلاصه‌ها"):
        with st.spinner("در حال ساخت خلاصهٔ هر سند..."):
            st.session_state.file_summaries = {
                name: summarize_chunks(chunks)
                for name, chunks in st.session_state.chunks_by_file.items()
            }
        with st.spinner("در حال ساخت خلاصهٔ کلی..."):
            combined = [
                Document(page_content=summary)
                for summary in st.session_state.file_summaries.values()
            ]
            st.session_state.overall_summary = summarize_chunks(combined)

    if st.session_state.overall_summary:
        st.subheader("خلاصهٔ کلی")
        st.write(st.session_state.overall_summary)
    for name, summary in st.session_state.file_summaries.items():
        with st.expander(f"📄 {name}"):
            st.write(summary)
    if not st.session_state.file_summaries:
        st.write("هنوز خلاصه‌ای ساخته نشده است. دکمهٔ «ساخت خلاصه‌ها» را بزنید.")

with tab_cards:
    num_cards = st.selectbox("تعداد فلش‌کارت‌ها", [10, 15, 20], index=0)
    if st.button("ساخت فلش‌کارت‌ها"):
        with st.spinner("در حال ساخت فلش‌کارت‌ها..."):
            try:
                st.session_state.flashcards = generate_flashcards(num_cards)
            except Exception:
                st.error("ساخت فلش‌کارت‌ها ممکن نشد. دوباره تلاش کنید.")

    if st.session_state.flashcards:
        for i, card in enumerate(st.session_state.flashcards):
            with st.expander(f"{i + 1}. {card['front']}"):
                st.write(card["back"])
    else:
        st.write("هنوز فلش‌کارتی ساخته نشده است. دکمهٔ «ساخت فلش‌کارت‌ها» را بزنید.")


with tab_quiz:
    num_questions = st.selectbox("تعداد سؤال‌ها", [5, 10], index=0)
    if st.button("ساخت آزمون"):
        with st.spinner("در حال ساخت سؤال‌ها..."):
            try:
                st.session_state.quiz = generate_quiz(num_questions)
            except Exception:
                st.error("ساخت آزمون ممکن نشد. دوباره تلاش کنید.")

    quiz = st.session_state.quiz
    if quiz:
        with st.form("quiz_form"):
            answers = []
            for i, q in enumerate(quiz):
                st.write(f"**{i + 1}. {q['question']}**")
                answers.append(
                    st.radio(
                        "یک گزینه را انتخاب کنید",
                        range(4),
                        format_func=lambda j, opts=q["options"]: opts[j],
                        key=f"q{i}",
                        label_visibility="collapsed",
                    )
                )
            submitted = st.form_submit_button("ثبت پاسخ‌ها")

        if submitted:
            score = sum(
                1 for i, q in enumerate(quiz) if answers[i] == q["answer"]
            )
            for i, q in enumerate(quiz):
                if answers[i] == q["answer"]:
                    st.success(f"سؤال {i + 1}: درست ✅ — {q['explanation']}")
                else:
                    correct = q["options"][q["answer"]]
                    st.error(
                        f"سؤال {i + 1}: نادرست ❌ — پاسخ درست: {correct}. "
                        f"{q['explanation']}"
                    )
            st.session_state.progress.append(
                {
                    "attempt": len(st.session_state.progress) + 1,
                    "score": score,
                    "total": len(quiz),
                    "percent": score / len(quiz) * 100,
                }
            )

    if st.session_state.get("progress"):
        st.subheader("پیشرفت")
        df = pd.DataFrame(st.session_state.progress).rename(
            columns={
                "attempt": "تلاش",
                "score": "نمره",
                "total": "تعداد سؤال",
                "percent": "درصد",
            }
        )
        st.bar_chart(df, x="تلاش", y="درصد")
        st.dataframe(df, hide_index=True)
    elif not quiz:
        st.write("هنوز آزمونی ساخته نشده است. دکمهٔ «ساخت آزمون» را بزنید.")

with tab_chat:
    for message in st.session_state.chat_history:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(message.content)

    question = st.chat_input("پرسشی دربارهٔ اسناد بنویسید...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.spinner("در حال فکر کردن..."):
            result = st.session_state.qa_chain.invoke(
                {"input": question, "chat_history": st.session_state.chat_history}
            )
        answer = result["answer"]
        st.session_state.chat_history += [
            HumanMessage(content=question),
            AIMessage(content=answer),
        ]
        with st.chat_message("assistant"):
            st.write(answer)
