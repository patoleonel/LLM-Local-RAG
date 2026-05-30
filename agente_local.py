import os

# 1. Parche de infraestructura para Git Bash (Lo que arreglamos recién)
if "SSL_CERT_FILE" in os.environ:
    del os.environ["SSL_CERT_FILE"]

# Importamos LLM directamente desde crewai
from crewai import Agent, Task, Crew, Process, LLM

# 2. Conexión al motor local usando el wrapper NATIVO de CrewAI
# Le agregamos "ollama/" adelante del nombre para que sepa qué protocolo usar
llm_local = LLM(
    model="ollama/qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0
)

# 3. Definición del Agente
analista_triage = Agent(
    role='Analista Senior de Triage Bancario',
    goal='Leer reclamos de clientes, extraer el DNI y determinar la urgencia (Alta, Media, Baja).',
    backstory='Eres un analista de operaciones meticuloso. Te aseguras de que el sistema reciba datos estructurados y limpios.',
    verbose=True,
    allow_delegation=False,
    llm=llm_local
)

# 4. La Tarea
mail_ingresante = """
Hola, buen día. Acabo de ver mi homebanking y me cobraron 3 veces la comisión 
por mantenimiento de cuenta dejándome el saldo en negativo. Mi DNI es 34.123.456. 
Necesito que me devuelvan la plata hoy mismo porque tengo que pagar el alquiler.
"""

tarea_clasificacion = Task(
    description=f'Analiza el siguiente correo: "{mail_ingresante}". Extrae el número de DNI y determina el nivel de urgencia del reclamo.',
    expected_output='Un formato JSON estricto con tres claves: "urgencia", "dni" (solo números), y "motivo_resumido".',
    agent=analista_triage
)

# 5. Orquestación del flujo
flujo_operativo = Crew(
    agents=[analista_triage],
    tasks=[tarea_clasificacion],
    process=Process.sequential
)

# 6. Ejecución
if __name__ == "__main__":
    print("Iniciando motor de inferencia local bancario...\n")
    resultado = flujo_operativo.kickoff()
    print("\n--- RESULTADO FINAL EN JSON ---")
    print(resultado)