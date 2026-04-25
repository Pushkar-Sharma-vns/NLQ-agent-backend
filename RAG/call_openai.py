import os
import sys
import time
import tiktoken
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from log_setup import setup_logger

load_dotenv()

generation_config = {
  "temperature": 0.15,
  "max_tokens": 15000,
  "stream": False, 
  "response_format": { "type": "json_object" }
}


class GPT:
    def __init__(self, model='gpt-4o') -> None:
        self.gpt_model = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.max_tries = 3
        self.sleep_time = 30
        self.input_tokens = 0 
        self.output_tokens = 0
        self.logger = setup_logger(__name__)

        self.query_tabular_prompt = '''
            You are an AI assistant specializing in extracting insights from documents and presenting them in a tabular format. Here's what you need to know:

            ### Context:
            The following text contains excerpts from multiple document pages related to the topic of interest. These excerpts provide background and specific details relevant to the question asked.

            ### Context Format:
            The context contains multiple document excerpts, each with an associated page number in the format [Page X].

            ### Instructions:
            1. Analyze the provided context carefully.
            2. If the answer cannot be found in the context, start your response with:
            > Note: This response is based on general knowledge as the information is not present in the provided document.
            > Provide data that aligns with the query but ensure the content is grounded in the provided context.
            3. If citing multiple pages for a single data point, list them together: [Page X, Y, Z]. If from a single page, cite the specific page number.
            4. Organize the response as tabular data in JSON format, where the structure (keys and values) is dynamically determined by the query and the provided context.
            5. Each row of the tabular data should be represented as a JSON object, with appropriate keys as column headers and values as data.
            6. Ensure that irrelevant pieces of context are ignored.
            7. Never hallucinate information, as this data will be used by the end customer who uploads documents.

            ### Response Format:
            - The output must be in JSON format.
            - Include a list of objects, where each object represents a row of tabular data.
            - Dynamically determine the keys (column headers) and values based on the query and the provided context.

            Example JSON format:
            ```json
            [
                {"Column1": "Data1", "Column2": "Data2", "Column3": "Data3"},
                {"Column1": "Data4", "Column2": "Data5", "Column3": "Data6"}
            ]
            ```

            ### Additional Notes:
            - Tailor the JSON structure dynamically based on the input query and data.
            - Ensure that the response adheres to the context provided whenever possible.
            - Keep the data concise and accurate.

            Response Format:
            <JSON output>
        '''

        self.query_prompt = '''
            You are an AI assistant helping to extract insights from documents. Here’s the information you’ll need:

            ### Context:
            The following text contains excerpts from multiple document pages related to the topic of interest. These excerpts provide background and specific details relevant to the question asked.

            ### Context Format:
            The context contains multiple document excerpts, each with an associated page number in the format [Page X].

            ### Instructions:
            1. Analyze the provided context carefully.
            2. If the answer cannot be found in the context, start your response with:
            > Note: This response is based on general knowledge as the information is not present in the provided document.
            > Answer it based on your knowledge but also try to keep the context based on the content provided to you

            4. If citing multiple pages for a single point, list them together: [Page X, Y, Z] and for content from single page add cite the page number for current content.
            5. Keep the answer concise and under 300 words.
            6. If some pieces of context are irrelevant to the question, ignore them.
            7. Most important thing is do not hallucinate anytime as this will be used by the end customer who uploads documents

            Response Format:
            {'answer': response}        

        '''

        self.query_response_format_prompt = '''
            You are an expert at determining the appropriate response format for a given query. The format can either be 'textual' or 'tabular', based on the nature and intent of the query.

            You will be provided with an input query or question asked by a user. Your task is to analyze the query and decide whether the expected output format should be 'textual' or 'tabular'.

            Response format types:
            1. **Textual**: If the query is simple and seeks a direct answer, explanation, or information that does not involve structured data like a table, graph, or key-value pair, select 'textual'.
            2. **Tabular**: If the query implies the need for structured data (e.g., tabular data, graphical representation, or key-value pairs) or if a tabular format would better convey the information, select 'tabular'.

            Ensure your output is strictly in JSON format.

            Response Format:
            {
                "response_format_type": "<response format>"
            }

            Here is the query form User:
        '''         


    def gpt_cost(self):
        price_per_input_token = 0.0000025 
        price_per_output_token = 0.000010

        total_llm_cost = (self.input_tokens * price_per_input_token) + (self.output_tokens * price_per_output_token)
        return total_llm_cost

    def num_tokens_from_string(self, string) -> int:
        """Returns the number of tokens in a text string."""
        encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
        num_tokens = len(encoding.encode(string))
        return num_tokens
    
    def get_query_response_format(self, query):
        try:
            # generation_config["response_format"] = { "type": "json_object" }
            final_prompt = f'''{self.query_response_format_prompt}\n\n### Question:\n"{query}" '''
            num_tokens = self.num_tokens_from_string(final_prompt)
            self.logger.info(f"Number of tokens in GPT4 input: {num_tokens}")

            response_list = self.generate_content_openai(final_prompt)
            llm_cost = self.gpt_cost()
            self.logger.info(f'Cost for this query is ${llm_cost}')

            return response_list, llm_cost
        except Exception as e:
            self.logger.info(f'Got some error in calling gpt. Error: {e}')

    def query_gpt_response(self, data, query, query_response_format):
        try:
            if query_response_format == 'textual':
                final_prompt = f'''{self.query_prompt}\n\n### Context:\n{data}\n\n### Query:\n"{query}" '''
                # generation_config["response_format"] = { "type": "json_object" }
            elif query_response_format == 'tabular':
                final_prompt = f'''{self.query_tabular_prompt}\n\n### Context:\n{data}\n\n### Query:\n"{query}" '''
            num_tokens = self.num_tokens_from_string(final_prompt)
            self.logger.info(f"Number of tokens in GPT4 input: {num_tokens}")

            response_list = self.generate_content_openai(final_prompt)
            llm_cost = self.gpt_cost()
            self.logger.info(f'Cost for this query is ${llm_cost}')

            return response_list, llm_cost
        except Exception as e:
            self.logger.info(f'Got some error in calling gpt. Error: {e}')

    def generate_content_openai(self, prompt, response_format=None):
        tries = 0
        while tries < self.max_tries:
            try:
                if response_format:
                    generation_config["response_format"] = response_format
                self.logger.info("Running OpenAI model")
                response = self.gpt_model.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "Act as a helpful assistant. You respond as a list of JSONs"},
                        {"role": "user", "content": prompt}
                    ],
                    timeout=self.sleep_time,  # Timeout set for 20 seconds
                    **generation_config
                )
                response_list = response.choices[0].message.content
                self.input_tokens = response.usage.prompt_tokens
                self.output_tokens = response.usage.completion_tokens
                self.logger.info("Finished running OpenAI model")

                if response_list:
                    return response_list
                else:
                    self.logger.info("Received empty response. Retrying...")
            except Exception as e:
                self.logger.error(f"Exception encountered: {e}")

            tries += 1
            time.sleep(self.sleep_time)
            if tries < self.max_tries:
                self.logger.info(f"OpenAI model failed. Retrying... (Attempt {tries+1}/{self.max_tries})")

        self.logger.info(f"GPT model gave empty response even after {self.max_tries} tries.")
        return '[{}]'