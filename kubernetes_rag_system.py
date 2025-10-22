#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kubernetes RAG System with Weaviate
A RAG system for Kubernetes questions that automatically classifies questions
and directs them to the appropriate data sources (markdown for theory, csv for practice).
"""


import weaviate
from weaviate.classes.query import MetadataQuery
import json
import re
import os
from typing import List, Dict, Any
from enum import Enum
from dotenv import load_dotenv
from time import sleep


load_dotenv()


os.environ["OPENAI_API_KEY"] = "" 



class QueryType(Enum):
    GENERAL_KNOWLEDGE = "general"  # questions about general knowledge -> "markdown"
    CLUSTER_STATUS = "cluster"     # questions about cluster status -> "csv"


class KubernetesRAGSystem:
    """Main class of the RAG system for Kubernetes"""
    
    def __init__(self, weaviate_url: str = "localhost", port: int = 8080):


        self.weaviate_url = weaviate_url
        self.port = port
        self.client = weaviate.connect_to_local(host=self.weaviate_url, port=self.port, grpc_port=50052)
        self.collection_name_examples = "PromQLExamples"
        self.collection_name_metrics = "PromQLMetrics"
        self.collection_name_functions = "PromQLFunctions"



        if self.client.is_live():
            print("Weaviate server is active.")
        else:
            print("Weaviate server is not responding.")


        
    def setup_collection_examples(self):
        """Creates a examples collection in Weaviate"""
        from weaviate.classes.config import Configure, Property, DataType
        
        # Delete the collection if it exists
        try:
            self.client.collections.delete(self.collection_name_examples)
            print(f"Deleted existing collection {self.collection_name_examples}")
        except:
            pass
        
        # Creating a collection with embedding only for the "text" field
        self.client.collections.create(
            name=self.collection_name_examples,
            vector_config=Configure.Vectors.text2vec_ollama(
                api_endpoint="http://host.docker.internal:11434",  # If using Docker you might need: (http://host.docker.internal:11434)
                model="nomic-embed-text",  # The model to use
                source_properties=["question"],  # only this field will be embedded
                name="question"
            ),
            generative_config=Configure.Generative.ollama(  # Configure the Ollama generative integration
                api_endpoint="http://host.docker.internal:11434",  # If using Docker you might need: (http://host.docker.internal:11434)
                model="llama3.1:70B"  # The model to use
            ),
            properties=[
                Property(name="question", data_type=DataType.TEXT, skip_vectorization=False),
                Property(name="query_template", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="parameters", data_type=DataType.TEXT, skip_vectorization=True)
            ]
        )
        print(f"Created collection {self.collection_name_examples}")

    
    def import_data_examples(self, json_file_path: str):
        """Imports data from a JSON file to Weaviate"""
        self.client.connect()
        collection = self.client.collections.get(self.collection_name_examples)
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(f"Loaded {len(data)} records from {json_file_path}")
        
        print("Starting data import to Weaviate...")


        with collection.batch.fixed_size(batch_size=100) as batch:

            imported_count = 0
            for item in data:
                weaviate_object = {
                    "question": item.get("question", ""),
                    "query_template": item.get("query_template", ""),
                    "parameters": json.dumps(item.get("parameters", {}), ensure_ascii=False)
                }
                
                batch.add_object(properties=weaviate_object)  #, vector=weaviate_object["text"])
                
                imported_count += 1
                
            if imported_count % 10 == 0:
                print(f"Imported {imported_count}/{len(data)} objects...")
        
        if len(collection.batch.failed_objects) > 0:
            print(f"Failed to import {len(collection.batch.failed_objects)} objects")


        self.client.close()  # Close the client after import  
        print(f"Successfully imported {int(imported_count) - len(collection.batch.failed_objects)} objects!")


    def setup_collection_metrics(self):
        """Creates a examples collection in Weaviate"""
        from weaviate.classes.config import Configure, Property, DataType
        
        # Delete the collection if it exists
        try:
            self.client.collections.delete(self.collection_name_metrics)
            print(f"Deleted existing collection {self.collection_name_metrics}")
        except:
            pass
        
        # Creating a collection with embedding only for the "text" field
        self.client.collections.create(
            name=self.collection_name_metrics,
            vector_config=Configure.Vectors.text2vec_ollama(
                api_endpoint="http://host.docker.internal:11434",  # If using Docker you might need: (http://host.docker.internal:11434)
                model="nomic-embed-text",  # The model to use
                source_properties=["question"],  # only this field will be embedded
                name="question"
            ),
            generative_config=Configure.Generative.ollama(  # Configure the Ollama generative integration
                api_endpoint="http://host.docker.internal:11434",  # If using Docker you might need: (http://host.docker.internal:11434)
                model="llama3.1:70B"  # The model to use
            ),
            properties=[
                Property(name="namedescription", data_type=DataType.TEXT, skip_vectorization=False),
                Property(name="metric_name", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="description", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="labels", data_type=DataType.TEXT, skip_vectorization=True)
            ]
        )
        print(f"Created collection {self.collection_name_metrics}")

    def import_data_metrics(self, json_file_path: str):
        """Imports data from a JSON file to Weaviate"""
        self.client.connect()
        collection = self.client.collections.get(self.collection_name_metrics)
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(f"Loaded {len(data)} records from {json_file_path}")
        
        print("Starting data import to Weaviate...")


        with collection.batch.fixed_size(batch_size=100) as batch:

            imported_count = 0
            for item in data:
                weaviate_object = {
                    "namedescription": f"{item.get("metric_name", "")}: {item.get("description", "")}",
                    "metric_name": item.get("metric_name", ""),
                    "description": item.get("description", ""),
                    "labels": json.dumps(item.get("labels", {}), ensure_ascii=False)
                }
                
                batch.add_object(properties=weaviate_object)  #, vector=weaviate_object["text"])
                
                imported_count += 1
                
            if imported_count % 10 == 0:
                print(f"Imported {imported_count}/{len(data)} objects...")
        
        if len(collection.batch.failed_objects) > 0:
            print(f"Failed to import {len(collection.batch.failed_objects)} objects")


        self.client.close()  # Close the client after import  
        print(f"Successfully imported {int(imported_count) - len(collection.batch.failed_objects)} objects!")


    def setup_collection_functions(self):
        """Creates a examples collection in Weaviate"""
        from weaviate.classes.config import Configure, Property, DataType
        
        # Delete the collection if it exists
        try:
            self.client.collections.delete(self.collection_name_functions)
            print(f"Deleted existing collection {self.collection_name_functions}")
        except:
            pass
        
        # Creating a collection with embedding only for the "text" field
        self.client.collections.create(
            name=self.collection_name_functions,
            vector_config=Configure.Vectors.text2vec_ollama(
                api_endpoint="http://host.docker.internal:11434",  # If using Docker you might need: (http://host.docker.internal:11434)
                model="nomic-embed-text",  # The model to use
                source_properties=["question"],  # only this field will be embedded
                name="question"
            ),
            generative_config=Configure.Generative.ollama(  # Configure the Ollama generative integration
                api_endpoint="http://host.docker.internal:11434",  # If using Docker you might need: (http://host.docker.internal:11434)
                model="llama3.1:70B"  # The model to use
            ),
            properties=[
                Property(name="function_name", data_type=DataType.TEXT, skip_vectorization=False),
                Property(name="description", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="signature", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="parameters", data_type=DataType.TEXT, skip_vectorization=True),
                Property(name="example", data_type=DataType.TEXT, skip_vectorization=True)
            ]
        )
        print(f"Created collection {self.collection_name_functions}")

    def import_data_functions(self, json_file_path: str):
        """Imports data from a JSON file to Weaviate"""
        self.client.connect()
        collection = self.client.collections.get(self.collection_name_functions)
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(f"Loaded {len(data)} records from {json_file_path}")
        
        print("Starting data import to Weaviate...")


        with collection.batch.fixed_size(batch_size=100) as batch:

            imported_count = 0
            for item in data:
                weaviate_object = {
                    "namedescription": f"{item.get("function_name", "")}: {item.get("description", "")}",
                    "function_name": item.get("function_name", ""),
                    "description": item.get("description", ""),
                    "signature": item.get("signature", ""),
                    "parameters": json.dumps(item.get("parameters", {}), ensure_ascii=False),
                    "example": item.get("example", "")
                }
                
                batch.add_object(properties=weaviate_object)  #, vector=weaviate_object["text"])
                
                imported_count += 1
                
            if imported_count % 10 == 0:
                print(f"Imported {imported_count}/{len(data)} objects...")
        
        if len(collection.batch.failed_objects) > 0:
            print(f"Failed to import {len(collection.batch.failed_objects)} objects")


        self.client.close()  # Close the client after import  
        print(f"Successfully imported {int(imported_count) - len(collection.batch.failed_objects)} objects!")

    
    def search_knowledge(self, query: str, collection_name: str, limit: int = 5) -> List[Dict[Any, Any]]:
        """Searches for relevant information from the database based on the question type"""
        collection = self.client.collections.get(collection_name)

        # Perform a vector search with a filter
        response = collection.query.near_text(
            query=query,
            limit=limit,
            return_metadata=MetadataQuery(certainty=True)
            # Select the appropriate filter based on the question type
            # return_properties=["text", "source", "chunk_type", "category", "section", "subsection", "query", "metadata_json"]
        )
        
        # Process the results
        results = []
        certainty =[]
        for obj in response.objects:
            result = obj.properties
            # print(f"=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=- {str(obj.metadata.certainty)} -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-")
            if obj.metadata.certainty != None:
                print("Podobieństwo do pytania: " + f"{obj.metadata.certainty * 100:.4f}")
            # Parse metadata from JSON string
            # try:
            #     result["metadata"] = json.loads(result["metadata_json"])
            #     response.objects
            # except:
            #     result["metadata"] = {}
            # del result["metadata_json"]
            results.append(result)
            
        return results
    
    def get_llm_context(self, user_question: str, limit: int = 5) -> Dict[str, Any]:
        """Main function to get context for the LLM"""
        # Classify the question
        # query_type = self.classify_query_type(user_question)
        
        # Search for relevant information
        result_examples = self.search_knowledge(user_question, self.collection_name_examples, limit)
        sleep(3)
        result_metrics = self.search_knowledge(user_question, self.collection_name_metrics, limit)
        result_functions = self.search_knowledge(user_question, self.collection_name_functions, limit)

        
        # Prepare the response for the LLM
        return {
            "user_question": user_question,
            "result_examples": result_examples,
            "result_metrics": result_metrics,
            "result_functions": result_functions,
        }


class KubernetesLLMIntegration:
    """Class integrating the RAG system with an LLM (OpenAI)"""
    
    def __init__(self, weaviate_url: str = "localhost", port: int = 8080):
        self.rag_system = KubernetesRAGSystem(weaviate_url, port)
        # OpenAI configuration from environment variable
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.collection_name_examples = "PromQLExamples"
        self.collection_name_metrics =  "PromQLMetrics"
        self.collection_name_functions = "PromQLFunctions"
        if not self.openai_api_key:
            print("WARNING: OPENAI_API_KEY is not set in environment variables!")
        
    def generate_response(self, user_question: str) -> Dict[str, Any]:
        """Generates an LLM response based on context from Weaviate"""
        # Get context from Weaviate
        context_from_weaviate = self.rag_system.get_llm_context(user_question)
        
        # Prepare the prompt for the LLM
        system_prompt = self._build_system_prompt(user_question, context_from_weaviate)
        
        # Actual OpenAI call (requires pip install openai)
        try:
            from openai import OpenAI
            openai = OpenAI(base_url="http://localhost:11434/v1", api_key=self.openai_api_key)
            
            response = openai.chat.completions.create(
                model="llama3.1:latest",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_question}
                ],
                temperature=0.1,
                max_tokens=1000
            )

            openai.close()
            
            return {
                "user_question": user_question,
                "llm_response": response.choices[0].message.content,
                "context_from_weaviate": context_from_weaviate,
                "system_prompt": system_prompt
                # "sources_count": len(context_from_weaviate["results"]),
                # "source_type": context_from_weaviate["source_type"]
            }
            
        except Exception as e:
            openai.close()
            return {
                "user_question": user_question,
                "error": f"LLM Error: {str(e)}",
                "context_used": context_from_weaviate
            }
    
    def _build_system_prompt(self, user_question: str, context: Dict[str, Any]) -> str:
        """Builds the system prompt based on the question type and context"""
        def format_examples(examples: List[Dict[str, Any]]) -> str:
            if not examples:
                return "Brak przykładów."
            lines = []
            for i, ex in enumerate(examples[:5], 1):
                q = ex.get("question") or ex.get("text") or ""
                qt = ex.get("query") or ex.get("query_template") or ""
                param = ex.get("parameters") or ""
                lines.append(f"{i}. {q}\n   PromQL: {qt}\n  Parameters: {param}")
            return "\n".join(lines)

        def format_metrics(metrics: List[Dict[str, Any]]) -> str:
            if not metrics:
                return "Brak metryk."
            lines = []
            for m in metrics[:20]:

                name = m.get("metric_name") or m.get("namedescription") or m.get("text") or ""
                desc = m.get("description") or ""
                labels = m.get("labels") or ""
                lines.append(f"- {name}: {desc}\n   Labels: {labels}")
            return "\n".join(lines)

        def format_functions(functions: List[Dict[str, Any]]) -> str:
            if not functions:
                return "Brak funkcji."
            lines = []
            for f in functions[:20]:
                name = f.get("function_name") or f.get("namedescription") or ""
                sig = f.get("signature") or ""
                desc = f.get("description") or ""
                param = f.get("parameters") or ""
                lines.append(f"- {name} {sig}\n  {desc}\n   Parameters: {param}")
            return "\n".join(lines)

        examples_txt = format_examples(context.get("result_examples", []))
        metrics_txt = format_metrics(context.get("result_metrics", []))
        functions_txt = format_functions(context.get("result_functions", []))

        prompt = (
            "Jesteś ekspertem od Prometheus i PromQL. Twoim zadaniem jest wygenerowanie JEDNEGO zapytania PromQL na podstawie prośby użytkownika.\n\n"
            f"Oto prośba użytkownika:\n{user_question}\n\n"
            "Aby Ci pomóc, oto kilka przykładów podobnych zapytań, które były już realizowane:\n"
            "--- PRZYKŁADY ---\n"
            f"{examples_txt}\n\n"
            "Możesz użyć następujących metryk, które istnieją w klastrze. Używaj tylko metryk z tej listy:\n"
            "--- DOSTĘPNE METRYKI ---\n"
            f"{metrics_txt}\n\n"
            "Do obliczeń możesz wykorzystać następujące funkcje PromQL:\n"
            "--- DOSTĘPNE FUNKCJE ---\n"
            f"{functions_txt}\n\n"
            "Na podstawie powyższych informacji, wygeneruj zapytanie PromQL, które odpowie na pytanie użytkownika.\n"
            "Zwróć tylko i wyłącznie kod zapytania. Jeśli nie jesteś w stanie go utworzyć, zwróć tekst \"ERROR\" i w nowej linii wyjaśnij, "
            "dlaczego nie możesz tego zrobić oraz zasugeruj, jakie inne informacje możesz wyciągnąć, bazując na dostępnych metrykach."
        )
        
        # Add results from Weaviate
        # for i, result in enumerate(context["results"][:3], 1):  # max 3 results
        #     prompt += f"\n{i}. Category: {result['category']}"
        #     prompt += f"\n   Section: {result['section']}"
        #     if result.get('query'):
        #         prompt += f"\n   PromQL Query: {result['query']}"
        #     prompt += f"\n   Description: {result['text'][:300]}...\n"
        
        # action_type = "If the question is about a specific cluster state, provide the appropriate PromQL query" if context['source_type'] == 'csv' else 'Explain the concepts clearly and understandably'
        
        # prompt += f"""\nYour tasks:
        #         1. Answer the user's question based ONLY on the provided context
        #         2. {action_type}
        #         3. If you do not have enough information, state it clearly
        #         4. Respond in English
        #         5. Be precise and specific"""
        
        return prompt


def main():
    """Test function"""
    print("=== KUBERNETES RAG SYSTEM TEST ===\n")
    
    # System initialization
    llm_integration = KubernetesLLMIntegration()
    
    # Example test questions
    test_questions = [
        "How many pods are running in the bookinfo namespace?",  # csv
        "Which containers are using the most CPU in bookinfo?",  # csv
        "What was the peak CPU usage in bookinfo namespace yesterday?"

    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"{i}. QUESTION: {question}")
        print("-" * 80)
        
        result = llm_integration.generate_response(question)

        
        print(f"User Question: {result.get('user_question', 'N/A')}")
        print(f"LLM response: {result.get('llm_response', 'N/A')}")
        print(f"Weaviate context: {result.get('context_from_weaviate', 'N/A')}")
        print(f"Full system prompt: {result.get('system_prompt', 'N/A')}")
        
        if 'llm_response' in result:
            print(f"\nLLM Response:\n{result['llm_response']}")
        elif 'error' in result:
            print(f"\nError: {result['error']}")
        
        print("\n" + "="*100 + "\n")


def setup_system():
    """Function for system setup - run once at the beginning"""
    print("=== SYSTEM SETUP ===")
    
    # Check if the data file exists
    json_file_examples = "complete_promql_examples_cleaned.json"
    json_file_metrics = "kubernetes_prometheus_metrics.json"
    json_file_functions = "promql_functions.json"

    list_of_files = [json_file_examples, json_file_metrics, json_file_functions]

    for file in list_of_files:
        if not os.path.exists(file):
            print(f"ERROR: File not found {file}")
            print("Make sure the data file is in the same directory.")
            return False
    
    # RAG system initialization
    rag_system = KubernetesRAGSystem()
    
    try:
        # Create collection
        print("1. Creating collection in Weaviate...")
        rag_system.setup_collection_examples()
        rag_system.setup_collection_metrics()
        rag_system.setup_collection_functions()

        
        # Import data
        print("2. Importing data...")
        rag_system.import_data_examples(json_file_examples)
        sleep(2)
        rag_system.import_data_metrics(json_file_metrics)
        sleep(2)
        rag_system.import_data_functions(json_file_functions)
        sleep(2)
        
        print("\n✅ System configured successfully!")
        print("You can now run main() for testing.")
        return True
        
    except Exception as e:
        print(f"❌ Error during setup: {str(e)}")
        print("Check if Weaviate is running at http://localhost:8080")
        rag_system.client.close()
        return False


if __name__ == "__main__":
    # Comment out the line below after the first run
    setup_system()  # Run this once at the beginning
    
    # System testing
    main()
