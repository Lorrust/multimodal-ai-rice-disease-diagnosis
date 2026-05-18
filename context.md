Contexto do Projeto: IAgro - Motor de Inteligência Artificial
=============================================================

1\. Visão Geral e Objetivo do TCC
---------------------------------

Este projeto consiste no desenvolvimento e avaliação de um motor de inferência multimodal especializado em fitossanidade. O foco central é a pesquisa: **"VIABILIDADE E EFICIÊNCIA DA APLICAÇÃO DE MODELOS DE INTELIGÊNCIA ARTIFICIAL NO DIAGNÓSTICO PRELIMINAR DE DOENÇAS EM PLANTAÇÕES DE ARROZ"**. Este código está sendo reutilizado de outro projeto, então já existe uma implementação de um modelo de IA. Preciso de um modelo para a implemtação do resto. Siga o padrão do projeto para implemetnar o que falta. 

A meta é realizar um **benchmark rigoroso** entre modelos multimodais para identificar a melhor solução em termos de acurácia diagnóstica e eficiência computacional.

### Modelos sob Avaliação:

*   **GPT-4.1** (OpenAI)
    
*   **Claude 3.5 Sonnet** (Anthropic)
    
*   **Gemini 3.1 Flash** (Google)
    

2\. Arquitetura Técnica (Backend Único)
---------------------------------------

O sistema é uma API de alto desempenho construída inteiramente em **Python**, utilizando uma arquitetura assíncrona para suportar operações de IA em larga escala.

*   **Framework Principal:** FastAPI (ASGI).
    
*   **Processamento de Documentos:** Docling (conversão e _chunking_ para RAG).
    
*   **Banco Vetorial:** ChromaDB (armazenamento de _embeddings_ técnicos).


3\. Estrutura de Diretórios e Responsabilidades
-----------------------------------------------

Você deve serguir e respeitar a seguinte organização de pastas:

*   **app/middleware/**: Implementação da instrumentação de performance. Deve capturar a latência interna e injetá-la no header X-Process-Time.
    
*   **app/services/**: Camada de integração com provedores de IA. Deve utilizar o _Service Pattern_ para garantir que as APIs de diferentes modelos possuam interfaces de chamada idênticas. Como este é um projeto reutilizado, mantenha o que já existe e altere para dicionar o que falta.
    
*   **data/**: Repositório de dados brutos. O dataset da Kaggle reside em data/kaggle/Rice\_Leaf\_AUG/, onde a estrutura de subpastas define o _Ground Truth_.
    
*   **scripts/benchmark/**: Core de avaliação experimental. Deve conter a lógica de iteração, coleta de métricas e geração de relatórios estatísticos.
    

4\. Diretrizes de Implementação
-------------------------------

### 4.1 Ciclo de Vida do Benchmark (run\_eval.py)

*   **Leitura de Dados:** Utilizar **Pandas** para mapear as imagens e rótulos baseados na estrutura de diretórios de /data.
    
*   **Execução Assíncrona:** Utilizar **asyncio** e **httpx**. É obrigatório o uso de asyncio.Semaphore para controlar a concorrência e evitar _Rate Limiting_ nas APIs externas.
    
*   **Volume de Teste:** 500 requisições por modelo.
    

### 4.2 Avaliação de Assertividade e Performance

*   **Métrica de Tempo:** Capturar exclusivamente a latência do servidor via header X-Process-Time, ignorando latências de rede externa.
    
*   **Métrica de Acerto:** A assertividade deve ser calculada via **Similaridade de Cosseno** entre o _embedding_ da resposta gerada pela IA e o rótulo esperado.
    
    *   Fórmula: $S\_c(A, B) = \\frac{A \\cdot B}{\\|A\\| \\|B\\|}$
        
*   **Persistência:** Salvar logs detalhados de cada inferência em CSV para auditoria posterior.
    

### 4.3 Visualização dos Resultados

Implementar um módulo de análise (visualize.py) utilizando **Seaborn** para gerar:

*   Comparativo de Acurácia (Bar Charts).
    
*   Distribuição de Latência (Boxplots/Violin Plots).
    
*   Cálculo de Percentis de Cauda ($P95$ e $P99$).

*   Deve ser medido os Tokens gastos por cada modelo (TPS).
    

5\. Restrições e Padrões de Código
----------------------------------

*   **Versão do Python:** 3.10 ou superior.
    
*   **Gestão de Dependências:** Poetry.
    
*   **Padronização:** Todo o código de integração com IA deve ser agnóstico ao modelo, permitindo a troca via configuração.
    
*   **Logs:** Implementar logging estruturado para monitorar o progresso das baterias de testes em tempo real.
    

6\. Caso seja possível implementar
----------------------------------
Melhore o RAG para ter dados mais concretos.

> **Nota:** Ignore qualquer referência a outros sistemas orquestradores ou frontends. Este ambiente é focado exclusivamente no desenvolvimento do motor de IA e no pipeline de benchmark. Priorize código limpo, tipagem estática (_Type Hints_) e tratamento de exceções robusto para falhas de API.

CASO FIQUE COM DÚVIDA O QUE DEVE SER FEITO, LEIA NOVAMENTE context.md para entender o que fazer, e não prossiga sem ter certeza.