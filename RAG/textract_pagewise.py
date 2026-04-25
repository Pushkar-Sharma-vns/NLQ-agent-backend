import os
import sys
import argparse
import boto3
import re
import fitz
import json
from pathlib import Path
from collections import defaultdict

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from log_setup import setup_logger


AWS_ACCESS_KEY_ID = ''
AWS_SECRET_KEY = ''


class PDFExtractionAndProcessing:
    def __init__(self) -> None:
        self.table_count = 0
        self.logger = setup_logger(__name__)
    
    def get_rows_columns_map(self, table_result, blocks_map):
        '''
        Create a mapping of rows and columns for the detected table, and collect confidence scores
        '''
        rows = {}
        scores = []
        for relationship in table_result['Relationships']:
            if relationship['Type'] == 'CHILD':
                for child_id in relationship['Ids']:
                    cell = blocks_map[child_id]
                    if cell['BlockType'] == 'CELL':
                        row_index = cell['RowIndex']
                        col_index = cell['ColumnIndex']
                        if row_index not in rows:
                            # create new row
                            rows[row_index] = {}
                        
                        # get confidence score
                        scores.append(str(cell['Confidence']))
                            
                        # get the text value
                        rows[row_index][col_index] = self.get_text(cell, blocks_map)
        return rows, scores


    def get_text(self, result, blocks_map):
        '''
        Extract text from a given result block, considering its relationships and type
        '''

        text = ''
        if 'Relationships' in result:
            for relationship in result['Relationships']:
                if relationship['Type'] == 'CHILD':
                    for child_id in relationship['Ids']:
                        word = blocks_map[child_id]
                        if word['BlockType'] == 'WORD':
                            if "," in word['Text'] and word['Text'].replace(",", "").isnumeric():
                                text += '"' + word['Text'] + '"' + ' '
                            else:
                                text += word['Text'] + ' '
                        if word['BlockType'] == 'SELECTION_ELEMENT':
                            if word['SelectionStatus'] =='SELECTED':
                                text +=  'X '
        return text


    def get_table_csv_results(self, file_name):
        '''
        Analyze the document using AWS Textract, extract text, tables, and key-value pairs, and return them
        '''

        bytes_test = bytearray(file_name)

        client = boto3.client(
                    'textract',
                    region_name='ap-south-1',
                    aws_access_key_id=AWS_ACCESS_KEY_ID,
                    aws_secret_access_key=AWS_SECRET_KEY,
                )

        response = client.analyze_document(Document={'Bytes': bytes_test}, FeatureTypes=['TABLES', 'FORMS'])

        # Get the text blocks
        blocks=response['Blocks']
        try:
            current_text = ''
            blocks_map = {}
            table_blocks = []
            key_map = {}
            value_map = {}
            block_map = {}
            for block in blocks:
                block_id = block['Id']
                blocks_map[block_id] = block
                block_map[block_id] = block
                if block['BlockType'] == 'LINE':
                    current_text += ' '
                    current_text += block['Text']
                if block['BlockType'] == "TABLE":
                    table_blocks.append(block)
                if block['BlockType'] == "KEY_VALUE_SET":
                    if 'KEY' in block['EntityTypes']:
                        key_map[block_id] = block
                    else:
                        value_map[block_id] = block

            
            # if len(table_blocks) <= 0:
            #     return "<b> NO Table FOUND </b>"
            
            csv = ''
            for index, table in enumerate(table_blocks):
                self.table_count += 1
                csv += self.generate_table_csv(table, blocks_map, index +1)
                csv += '\n\n'
        except:
            print("error")
        
        return current_text, csv, key_map, value_map, block_map

    def generate_table_csv(self, table_result, blocks_map, table_index):
        '''
        Generate a CSV string representation of a detected table, including row and column information
        '''
        rows, scores = self.get_rows_columns_map(table_result, blocks_map)

        table_id = 'Table_' + str(table_index)
        
        # get cells.
        csv = 'Table: {0}\n\n'.format(table_id)

        for row_index, cols in rows.items():
            for col_index, text in cols.items():
                col_indices = len(cols.items())
                csv += '{}'.format(text) + ","
            csv += '\n'

        csv += '\n\n\n'
        return csv

    def get_kv_relationship(self, key_map, value_map, block_map):
        '''
        Create a key-value relationship mapping based on detected key-value pairs in the document
        '''
        kvs = defaultdict(list)
        for block_id, key_block in key_map.items():
            value_block = self.find_value_block(key_block, value_map)
            key = self.get_text_kv(key_block, block_map)
            val = self.get_text_kv(value_block, block_map)
            kvs[key].append(val)
        return kvs


    def find_value_block(self, key_block, value_map):
        '''
        Find the corresponding value block for a given key block
        '''
        for relationship in key_block['Relationships']:
            if relationship['Type'] == 'VALUE':
                for value_id in relationship['Ids']:
                    value_block = value_map[value_id]
        return value_block


    def get_text_kv(self, result, blocks_map):
        '''
        Extract text from a key-value result block, considering its relationships and type
        '''
        text = ''
        if 'Relationships' in result:
            for relationship in result['Relationships']:
                if relationship['Type'] == 'CHILD':
                    for child_id in relationship['Ids']:
                        word = blocks_map[child_id]
                        if word['BlockType'] == 'WORD':
                            text += word['Text'] + ' '
                        if word['BlockType'] == 'SELECTION_ELEMENT':
                            if word['SelectionStatus'] == 'SELECTED':
                                text += 'X '

        return text


    def search_value(self, kvs, search_key):
        '''
        Search for a value in the key-value pairs using a specified search key
        '''
        for key, value in kvs.items():
            if re.search(search_key, key, re.IGNORECASE):
                return value

    def calculate_textract_price(self, num_pages, region='us-east-1'):
        '''
        Calculate the cost of processing the document using AWS Textract based on the number of pages and tables
        '''

        price_per_page = 0.0015
        price_per_table = 0.015

        total_price = (num_pages * price_per_page) + (self.table_count * price_per_table)
        return total_price

    def saving_all_extracted_data(self, pdf_path, request_id):
        '''
        Extract text, tables, and form data from the PDF, save them as files, and calculate the processing cost
        '''
        pdf_document = fitz.open(pdf_path)
        extracted_data_page_wise = {}

        page_num = 1
        self.logger.info('\n----------PDF extraction started----------\n')
        self.logger.info(f'Total number of pages for extraction = {len(pdf_document)}')
        for page_num in range(len(pdf_document)):
            try:
                # if page_num not in [3]:
                #     continue
                temp_text = ''
                temp_table_csv = ''
                temp_kvs = {}
                page = pdf_document.load_page(page_num)
                pix = page.get_pixmap()
                image_bytes = pix.tobytes(output="jpg")

                try:
                    temp_text, temp_table_csv, key_map, value_map, block_map = self.get_table_csv_results(image_bytes)
                except:
                    result = self.get_table_csv_results(image_bytes)
                    print('error')
                temp_kvs = self.get_kv_relationship(key_map, value_map, block_map)
                self.logger.info(f'Data extracted in table and form format for page number {page_num}')

                # form_data = {'form_data': kvs}
                form_data = temp_kvs

                extracted_data_page_wise[page_num] = f"Page Text:\n{temp_text}\n\nPage Table Data:\n{temp_table_csv}\n\nPage Data as Key Value Pair:\n{form_data}" 

            except Exception as e:
                self.logger.info(f'Warning! Got error while extracting data for page {page_num}. Error: {e}')
                print(e)

        print(f'-----PDF extraction completed-----')
        self.logger.info('\n-----PDF extraction completed-----\n')

        pdf_extracted_data_path = f'data_new/{request_id}_extracted_data.json'
        # os.makedirs(pdf_extracted_data_path, exist_ok=True)
        with open(pdf_extracted_data_path, 'w') as json_file:
            json.dump(extracted_data_page_wise, json_file, indent=4)
        self.logger.info(f'PDF Extracted page data is saved in file {pdf_extracted_data_path}')

        total_price = self.calculate_textract_price(page_num)
        self.logger.info(f'\nPricing estimation for data extraction from pdf using textract is: ${total_price}\n')

        pdf_document.close()
        return extracted_data_page_wise, total_price
        # return table_csv, kvs
  
    # def main(self, pdf_path):
    #     pdf_document = fitz.open(pdf_path)
    #     page_count = len(pdf_document)

    #     extracted_data_page_wise, total_price = self.saving_all_extracted_data(pdf_document) + 1

    #     print(page_count)
    #     print(f'-----PDF extraction completed-----')
    #     self.logger.info('\n-----PDF extraction completed-----\n')
    #     pdf_document.close()

    #     return extracted_data_page_wise, total_price

