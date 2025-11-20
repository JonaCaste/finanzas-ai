import os
from langchain.agents import create_agent
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain.tools import tool

from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

from langchain_core.runnables import Runnable

from langchain_core.tools.structured import StructuredTool # Importante para crear la tool manualmente

from langchain_core.messages.ai import AIMessage

class RagAgentService:

    # Variables generales
    GEMINI_API_KEY: str
    context_file_path: str

    # Variables RAG
    model: ChatGoogleGenerativeAI
    #agent: ? # TODO

    # Variables Embebidos
    embeddings: OllamaEmbeddings
    vector_store: InMemoryVectorStore


    # Variable de clase para guardar la instancia única
    _instance = None
    def __new__(cls, *args, **kwargs):
        """
        Patrón Singleton: Si la instancia ya existe, la devuelve.
        Si no, crea una nueva.
        """
        if cls._instance is None:
            cls._instance = super(RagAgentService, cls).__new__(cls)
        return cls._instance
    
    @classmethod
    def get_instance(cls):
        """
        Método estático para obtener la instancia desde cualquier lugar
        sin necesidad de pasar argumentos.
        """
        if cls._instance is None:
            raise RuntimeError("El servicio RAG no ha sido inicializado. Llámalo primero desde el main.")
        return cls._instance

    def __init__(self, gemini_api_key: str, context_file_path: str):
        """
        Constructor de la clase.
        1. Recibe parámetros de configuración.
        2. Inicializa el servicio invocando la lógica de construcción.
        """

        # Si ya fue inicializado, no hacemos nada
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        # Validamos que si es la primera vez, vengan los argumentos
        if not gemini_api_key or not context_file_path:
             raise ValueError("Se requiere API KEY y PATH para la primera inicialización")
        
        print("--- CREANDO INSTANCIA ÚNICA (SINGLETON) DEL RAG ---")

        # Inicializamos las variables de instancia aquí
        self.GEMINI_API_KEY = gemini_api_key
        self.context_file_path = context_file_path
        
        # Placeholders para los componentes
        # Variables RAG
        self.model = None
        self.agent = None
        # Variables Embebidos
        self.embeddings = None 
        self.vector_store = None 
        
        # Iniciamos
        self._iniciar_servicio()
        

    def _iniciar_servicio(self) -> Runnable:
        """
        Iniciamos todos los modelos y servicios necesarios, adicionalmente cargamos los archivos de contexto, los embebemos y almacenamos en la DB vectorial.
        Creamos el agente Rag
        """
        print("--- Iniciando servicio RAG y cargando modelos ---")

        # Definimos los servicios basicos del RAG
        self.define_model()
        self.define_embedding_model()
        self.define_vectorial_db()

        context_docs = self.load_context_files(self.context_file_path)
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
        all_splits = text_splitter.split_documents(context_docs)

        # Index chunks
        _ = self.vector_store.add_documents(documents=all_splits)

        # Gemini
        # ---------------------------------------------------------
        # 2. CREACIÓN MANUAL DE LA TOOL
        # Vinculamos el método self.retrieve_context a la herramienta
        # ---------------------------------------------------------
        tool_recuperacion = StructuredTool.from_function(
            func=self.retrieve_context,
            name="retrieve_context",
            description="Útil para buscar información específica sobre finanzas personales, ingresos y gastos en los documentos."
        )

        tools = [tool_recuperacion]


        # If desired, specify custom instructions
        prompt = (
            "Tu tienes acceso a la herramienta que recupera el contexto de unos ingresos personales."
            "Utiliza esta información para comportarte como un experto en finanzas personales y responder las querys con la información especifica"
        )
        self.agent = create_agent(self.model, tools, system_prompt=prompt)

        print("--- Agente RAG creado ---")
    

    def define_model(self):
        '''
        Función que inicia el modelo LLM que vamos a utilizar
        '''
        os.environ["GOOGLE_API_KEY"] = self.GEMINI_API_KEY
        self.model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")#google_genai:gemini-2.5-flash-lite

    def define_embedding_model(self):
        '''
        Función que inicia el modelo que realizará los embebidos para guardar el contexto en la DB vectorial
        '''
        # Configuración del modelo Ollama
        self.embeddings = OllamaEmbeddings(model="llama3.2:3b")

    def define_vectorial_db(self):
        '''
        Función que inicia el servicio de la DB vectorial
        '''
        # Base vectorial en memoria
        self.vector_store = InMemoryVectorStore(self.embeddings)

    def load_context_files(self, context_path: str):
        '''
        Recorremos la carpeta de contexto para cargar los archivos
        '''
        docs=[]

        pdf_loader = DirectoryLoader(
            context_path,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader  # cada archivo .pdf será procesado por PyPDFLoader
        )
        docs = pdf_loader.load()

        print(f"Archivos encontrado y cargados en el contexto: {docs}")

        # # PDFs
        # for p in base.glob("**/*.pdf"):
        #     loader = PyPDFLoader(str(p))
        #     pdf_docs = loader.load()
        #     # añade metadata consistente
        #     for d in pdf_docs:
        #         d.metadata["source_file"] = str(p.name)
        #     docs.extend(pdf_docs)

        return docs



    def consultar(self, query: str) -> str:
        """
        Función pública que invoca el RAG.
        Utiliza el agente para generar todo el pipeline del RAG.
        """
        if not self.agent:
            raise ValueError("El servicio RAG no se ha inicializado correctamente.")
        
        print(f"Procesando pregunta: {query}")

        final_response = "No se generó respuesta." # Variable auxiliar para almacenar la ultima respuesta del pipeline

        # for step in self.agent.stream(
        #     {"messages": [{"role": "user", "content": query}]},
        #     stream_mode="values",
        # ):
        #     content = step["messages"][-1].content
        #     if content:
        #         final_response = content
        
        # return final_response

        
        # # Iteramos sobre los pasos
        # for step in self.agent.stream(
        #     {"messages": [{"role": "user", "content": query}]},
        #     stream_mode="values",
        # ):
        #     last_msg = step["messages"][-1]
            
        #     # LÓGICA DE FILTRADO:
        #     # 1. Verificamos si el mensaje es de la IA (no del usuario ni de una Tool)
        #     # 2. Verificamos que tenga contenido de texto real
        #     # 3. Verificamos que NO sea una llamada a una herramienta (tool_calls debe estar vacío o no existir)
            
        #     if isinstance(last_msg, AIMessage) and last_msg.content:
        #         # A veces la IA genera contenido Y llama a una herramienta al mismo tiempo.
        #         # Generalmente queremos la respuesta cuando YA NO hay tool_calls pendientes.
        #         if not last_msg.tool_calls:
        #             final_response = last_msg.content

        # return final_response
    
        # invoke ejecuta todo el grafo y retorna el estado FINAL
        result = self.agent.invoke({"messages": [("user", query)]})
        
        # El estado final contiene la lista de todos los mensajes.
        # El último mensaje debería ser la respuesta de la IA.
        last_message = result["messages"][-1]
        
        # Validamos que el último mensaje tenga contenido
        if last_message.content:
            return last_message.content
        
        return final_response
    

    # Construct a tool for retrieving context
    #@tool(response_format="content_and_artifact")
    def retrieve_context(self, query: str):
        """Retrieve information to help answer a query."""
        retrieved_docs = self.vector_store.similarity_search(query, k=2)
        serialized = "\n\n".join(
            (f"Source: {doc.metadata}\nContent: {doc.page_content}")
            for doc in retrieved_docs
        )
        return serialized, retrieved_docs


    
