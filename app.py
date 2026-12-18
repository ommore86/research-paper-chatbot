
import os
import uuid
import gc
import logging
from functools import lru_cache

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import PyPDF2

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UPLOAD_FOLDER = "/tmp/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

os.environ["HF_HOME"] = "/tmp/huggingface"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

qa_chains = {}


@lru_cache(maxsize=1)
def get_embedder():
    logger.info("Loading embedding model...")

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@lru_cache(maxsize=1)
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    logger.info("Initializing Groq LLM...")

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        max_tokens=512,
        api_key=api_key
    )


def extract_text_from_pdf(path):
    text_parts = []

    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)

        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")

        for page in reader.pages:
            text_parts.append(page.extract_text() or "")

    return "\n".join(text_parts).strip()


def build_qa_for_pdf(path):

    text = extract_text_from_pdf(path)

    if not text:
        raise ValueError(
            "No readable text found. This may be a scanned PDF."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    if not chunks:
        raise ValueError("Could not generate text chunks.")

    logger.info("Generated %d chunks.", len(chunks))

    embedding = get_embedder()

    vectorstore = FAISS.from_texts(
        chunks,
        embedding
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": min(5, len(chunks))}
    )

    qa = RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=retriever
    )

    return qa


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify({"status": "healthy"}), 200


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():

    file = request.files.get("file")

    if not file or not file.filename:
        return jsonify({"error": "Please select a PDF."}), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported."}), 400

    filename = f"{uuid.uuid4()}_{secure_filename(file.filename)}"
    path = os.path.join(UPLOAD_FOLDER, filename)

    try:
        file.save(path)

        qa_chains[filename] = build_qa_for_pdf(path)

        logger.info("Successfully processed PDF: %s", filename)

        return jsonify({
            "file_id": filename,
            "message": "PDF uploaded and processed successfully."
        }), 200

    except Exception as e:
        logger.exception("PDF processing failed")

        qa_chains.pop(filename, None)

        return jsonify({
            "error": str(e) if isinstance(e, ValueError)
            else "PDF processing failed. Check server logs."
        }), 500

    finally:
        if os.path.exists(path):
            os.remove(path)


@app.route("/ask", methods=["POST"])
def ask_question():

    data = request.get_json(silent=True) or {}

    file_id = data.get("file_id")
    question = (data.get("question") or "").strip()

    if not file_id or not question:
        return jsonify({
            "error": "Missing file ID or question."
        }), 400

    qa_chain = qa_chains.get(file_id)

    if not qa_chain:
        return jsonify({
            "error": "PDF not found. Please upload it again."
        }), 404

    try:
        result = qa_chain.invoke({"query": question})

        answer = result.get("result", "")

        return jsonify({"answer": answer}), 200

    except Exception:
        logger.exception("Question answering failed")

        return jsonify({
            "error": "Could not generate an answer. Please try again."
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "PDF exceeds the 20 MB upload limit."
    }), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
