from typing import Dict
from tools.RagAgentService import RagAgentService

class AgentService:
    @staticmethod
    def query_agent(data: Dict) -> Dict:
        """
        Processes a query user.

        Validates input fields before proceeding.

        Required fields:
        - query: str

        :param data: Dictionary with query.
        :return: Dictionary with response.

        Raises:
            HTTPException: If any required field is missing or has invalid type/format.
        """

        # Validate required fields and types
        required_fields = {
            'query': str
        }

        for field, expected_type in required_fields.items():
            if field not in data:
                return {"error": f"'{field}' is required."}
            if not isinstance(data[field], expected_type):
                return {"error": f"'{field}' must be of type {expected_type}."}
            
        #Validate that query is not empty
        if not data["query"]:
            raise ValueError("The 'query' must be a non-empty.")

        mi_rag = RagAgentService.get_instance()
        resultado = mi_rag.consultar(data["query"])

        # 3. Mostramos el resultado
        print(f"\n🤖 BOT: {resultado}")

        data = {
            'response': resultado
        }
        
        return data