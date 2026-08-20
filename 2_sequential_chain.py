from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
import os

os.environ['LANGCHAIN_PROJECT'] = 'Learning Langsmith - Seq Chain'

load_dotenv()

prompt1 = PromptTemplate(template='Generate a detailed report on {topic}',
                         input_variables=['topic'])

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text'])

model1 = init_chat_model('google_genai:gemini-3.1-flash-lite')
model2 = init_chat_model('google_genai:gemini-3.5-flash')

parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

CONFIG = {
    'run_name': 'sequential chain',
    'tags': ['llm app', 'report generation', 'summarization'],
    'metadata': {
        'model1': 'gemini 3.1 flash lite',
        'model2': 'gemini 3.5 flash'
    }
}

result = chain.invoke({'topic': 'Unemployment in India'}, config=CONFIG)

print(result)
