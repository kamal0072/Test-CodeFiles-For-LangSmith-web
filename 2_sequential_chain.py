from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
os.environ["LANGCHAIN_PROJECT"] = "Sequential LLM AI Project"

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.2-3B-Instruct",
        task="text-generation",
        max_new_tokens=100,
    )
)
parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser
config = {
    'run_name': 'Sequential LLM AI Project',
    'tag' : ['llm_app', 'report generation', 'summary generation'],
    'metadata' : {'project': 'Sequential LLM AI Project'}
}
result = chain.invoke({'topic': 'list presidents of India'}, config=config)

print(result)
