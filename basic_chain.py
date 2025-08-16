import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.llms import HuggingFaceHub
from langchain_community.chat_models.huggingface import ChatHuggingFace
from langchain_community.llms.ollama import Ollama

from dotenv import load_dotenv


MISTRAL_ID = "mistralai/Mistral-7B-Instruct-v0.1"
ZEPHYR_ID = "HuggingFaceH4/zephyr-7b-beta"
GEMMA_ID = "gemma3n"

def ollama_model(model_id, temperature=0.1, top_k=50, top_p=0.7, num_predict=1024):
    llm = Ollama(
        model=model_id,
        # You can take out the callback manager to stop printing things to the terminal stdout.
        # callback_manager=CallbackManager([StreamingStdOutCallbackHandler()])
    )

    # These parameters are documented for Ollama at
    # https://github.com/ollama/ollama/blob/main/docs/modelfile.md
    llm = llm.bind(temperature=temperature, top_k=top_k, top_p=top_p, num_predict=num_predict)

    return llm


def get_model(repo_id=ZEPHYR_ID, **kwargs):
    if repo_id == "ChatGPT":
        chat_model = ChatOpenAI(temperature=0, **kwargs)
    elif str(repo_id).startswith("ollama"):
        model_name = str(repo_id).split('/')[1]
        chat_model = ollama_model(model_name)
    else:
        huggingfacehub_api_token = kwargs.get("HUGGINGFACEHUB_API_TOKEN", None)
        if not huggingfacehub_api_token:
            huggingfacehub_api_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN", None)
        if huggingfacehub_api_token:
            os.environ["HF_TOKEN"] = huggingfacehub_api_token
        else:
            raise ValueError("HUGGINGFACEHUB_API_TOKEN environment variable is required for HuggingFace models")

        llm = HuggingFaceHub(
            repo_id=repo_id,
            task="text-generation",
            model_kwargs={
                "max_new_tokens": 512,
                "top_k": 30,
                "temperature": 0.1,
                "repetition_penalty": 1.03,
                "huggingfacehub_api_token": huggingfacehub_api_token,
            })
        chat_model = ChatHuggingFace(llm=llm)
    return chat_model


def basic_chain(model=None, prompt=None):
    if not model:
        model = get_model()
    if not prompt:
        prompt = ChatPromptTemplate.from_template("Tell me the most noteworthy books by the author {author}")

    chain = prompt | model
    return chain


def main():
    load_dotenv()

    prompt = ChatPromptTemplate.from_template("Tell me the most noteworthy books by the author {author}")
    #model = get_model("ChatGPT")
    model = get_model("ollama/gemma3n")
    chain = basic_chain(model=model, prompt=prompt) | StrOutputParser()

    results = chain.invoke({"author": "William Faulkner"})
    print(results)


if __name__ == '__main__':
    main()
