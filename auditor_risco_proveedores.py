import operator
from typing import Annotated, Sequence, TypedDict
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

# --- 1. HERRAMIENTAS ---
search_tool = DuckDuckGoSearchRun()

# --- 2. ESTADO DEL GRAFO ---
class AuditorState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next_agent: str

# --- 3. NODOS DE AGENTES ---

def environmental_compliance_node(state: AuditorState):
    """Busca sanciones ambientales, cierres de plantas o multas en fábricas químicas."""
    supplier_info = state["messages"][0].content
    # Buscamos noticias sobre cumplimiento ambiental (EHS) y sanciones
    query = f"environmental sanctions factory closure {supplier_info} pollution fines 2025 2026"
    results = search_tool.run(query)
    
    llm = ChatOllama(model="mistral", temperature=0)
    prompt = SystemMessage(content=(
        "Eres un Inspector de Cumplimiento Ambiental (EHS). Tu misión es detectar si el proveedor "
        "o su planta de fabricación ha tenido sanciones por contaminación, cierres ordenados por el "
        "gobierno o problemas de seguridad laboral. Reporta incidentes específicos."
    ))
    response = llm.invoke([prompt, HumanMessage(content=f"Resultados de búsqueda: {results}")])
    response.name = "ehs_inspector"
    return {"messages": [response]}

def quality_cert_node(state: AuditorState):
    """Revisa alertas de la FDA (Warning Letters), certificaciones GMP y problemas de calidad."""
    supplier_info = state["messages"][0].content
    # Buscamos inspecciones de la FDA, EMA y certificados GMP
    query = f"{supplier_info} FDA Warning Letter GMP certificate inspection results quality issues"
    results = search_tool.run(query)
    
    llm = ChatOllama(model="mistral", temperature=0)
    prompt = SystemMessage(content=(
        "Eres un Auditor de Calidad Farmacéutica (QA). Busca señales de 'Warning Letters' de la FDA, "
        "fallos en inspecciones de la EMA o problemas con la pureza de los principios activos (API). "
        "Evalúa si sus certificados GMP (Good Manufacturing Practices) están vigentes o en riesgo."
    ))
    response = llm.invoke([prompt, HumanMessage(content=f"Datos de calidad: {results}")])
    response.name = "qa_auditor"
    return {"messages": [response]}

def supply_risk_manager_node(state: AuditorState):
    """Emite un semáforo de riesgo y plan de contingencia."""
    llm = ChatOllama(model="mistral", temperature=0)
    context = state["messages"][-1].content
    
    prompt = SystemMessage(content=(
        "Eres un Gerente de Riesgos de Cadena de Suministro. Basado en los informes previos, "
        "emite un veredicto de riesgo utilizando un SEMÁFORO: \n"
        "🟢 VERDE: Proveedor confiable. \n"
        "🟡 AMARILLO: Riesgo moderado. Monitorización estrecha. \n"
        "🔴 ROJO: Alto riesgo de interrupción. Buscar alternativa urgente. \n\n"
        "ESTRUCTURA: \n"
        "1. NIVEL DE RIESGO. \n"
        "2. JUSTIFICACIÓN (Ambiental + Calidad). \n"
        "3. ACCIÓN RECOMENDADA (Ej: Realizar auditoría presencial, aumentar stock de seguridad)."
    ))
    response = llm.invoke([prompt, HumanMessage(content=f"Análisis consolidado: {context}")])
    response.name = "risk_manager"
    return {"messages": [response]}

# --- 4. LÓGICA DE CONTROL ---

def manager_node(state: AuditorState):
    if len(state["messages"]) <= 1: return {"next_agent": "ehs_inspector"}
    last_actor = state["messages"][-1].name
    if last_actor == "ehs_inspector": return {"next_agent": "qa_auditor"}
    if last_actor == "qa_auditor": return {"next_agent": "risk_manager"}
    return {"next_agent": "FINISH"}

workflow = StateGraph(AuditorState)
workflow.add_node("manager", manager_node)
workflow.add_node("ehs_inspector", environmental_compliance_node)
workflow.add_node("qa_auditor", quality_cert_node)
workflow.add_node("risk_manager", supply_risk_manager_node)

workflow.set_entry_point("manager")
workflow.add_edge("ehs_inspector", "manager")
workflow.add_edge("qa_auditor", "manager")
workflow.add_edge("risk_manager", "manager")

workflow.add_conditional_edges("manager", lambda x: x["next_agent"], {
    "ehs_inspector": "ehs_inspector",
    "qa_auditor": "qa_auditor",
    "risk_manager": "risk_manager",
    "FINISH": END
})

app = workflow.compile()

if __name__ == "__main__":
    # Ejemplo con un gigante de la fabricación de APIs (puedes probar con plantas en India o China)
    inputs_1 = {"messages": [HumanMessage(content="Dr. Reddy's Laboratories (API Manufacturing plants India)")]}
    inputs_2 = {"messages": [HumanMessage(content="Intas Pharmaceuticals (Sanand plant) FDA Import Alert and sterility failure reports")]}
    inputs = {"messages": [HumanMessage(content="Zhejiang Huahai Pharmaceutical (Nitrosamine impurities and EMA/FDA non-compliance history)")]}
    for s in app.stream(inputs, {"recursion_limit": 10}):
        node_name = list(s.keys())[0]
        if node_name != "manager" and node_name != "__end__":
            print(f"\n--- {node_name.upper()} ---")
            print(s[node_name]["messages"][-1].content)
            print("-" * 60)