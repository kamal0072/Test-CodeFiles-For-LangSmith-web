from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings

load_dotenv()
# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

parser = StrOutputParser()

model = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.2-3B-Instruct",
        task="text-generation",
        max_new_tokens=100,
    )
)

# Chain: prompt → model → parser
chain = prompt |model | parser
# Run it
result = chain.invoke({"question": "Recipe of a biryani"})
print(result)
