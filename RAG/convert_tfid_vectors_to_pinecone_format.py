import re
import ast

# Sample sparse embeddings as a string
sparse_string = row['sparse_embeddings']

# Regular expression to extract indices and values
pattern = r"\((0, (\d+))\)\s*([\d\.]+)"
matches = re.findall(pattern, sparse_string)

# Convert to Pinecone format
indices = [int(match[1]) for match in matches]  # Extract the index part
values = [float(match[2]) for match in matches]  # Extract the corresponding value

# Create Pinecone's sparse format
sparse_embedding = {
    "indices": indices,
    "values": values
}