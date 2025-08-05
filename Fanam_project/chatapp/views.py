
import os
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.document import Document
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv


load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")


DATASET_PATH = 'chatapp/dataset.txt'   
FAISS_PATH = 'chatapp/vector_store'    


def load_dataset(file_path):
    """
    Load dataset from text file.
    Each line = one document.
    Empty lines are ignored.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = [line.strip() for line in file.readlines() if line.strip()]
        return [Document(page_content=line) for line in content]
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return []


def generate_fallback_response():
    """Fallback message when no relevant answer is found"""
    return (
        "I'm sorry, I couldn't find a precise answer in our records. "
        "Provide the most relevant answer if possible. "
        "For more detailed help, please register with us."
    )



prompt_template = """
You are an expert financial assistant. Provide clear and accurate answers based on the documents.


Question:
{question}

Context:
{context}

Instructions:
- If the answer is found in the context, provide a clear, concise, and complete response.
- If the context partially answers the question, say what is known and explain what is missing.
- If the answer cannot be found in the context, say: "The answer is not available in the provided context."
- Never guess or invent facts.
- Use bullet points or numbered lists if appropriate for clarity.

"""


@csrf_exempt
def Fanam_project(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'Invalid request method. Please use POST.'}, status=405)

    try:
        data = json.loads(request.body.decode("utf-8"))
        question = data.get("question")

        if not question:
            return JsonResponse({"error": "Missing 'question' in request"}, status=400)


        embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        if os.path.exists(FAISS_PATH):
        
            vectordb = FAISS.load_local(FAISS_PATH, embedding, allow_dangerous_deserialization=True)
        else:
           
            raw_documents = load_dataset(DATASET_PATH)
            if not raw_documents:
                return JsonResponse({"error": "No documents found in dataset.txt."}, status=404)

           
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            documents = splitter.split_documents(raw_documents)

           
            vectordb = FAISS.from_documents(documents, embedding)
            vectordb.save_local(FAISS_PATH)
            print("FAISS vector store created and saved successfully.")

      
        retriever = vectordb.as_retriever()
        related_docs = retriever.get_relevant_documents(question)

        if not related_docs:
            return JsonResponse({"response": generate_fallback_response()}, status=201)

        context = "\n\n".join([doc.page_content for doc in related_docs])

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-lite",
            google_api_key=API_KEY,
            temperature=0.2,
        )

        prompt = PromptTemplate(
            input_variables=["question", "context"],
            template=prompt_template
        )
        final_prompt = prompt.format(question=question, context=context)

        response = llm.invoke(final_prompt)

        return JsonResponse({"response": response.content}, status=201)

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)











