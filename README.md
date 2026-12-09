# visaocomputacional

Reconhecimento facial com visão computacional em Python: captura imagens do rosto pela webcam, treina um modelo com transfer learning (MobileNetV2) e reconhece o usuário em tempo real.

## O que faz

- **Captura** — `app.py`: interface em Tkinter que captura imagens do rosto pela webcam (Haar Cascade) e salva em `dataset/<nome>/`.
- **Treinamento** — `treinamento.py`: treina o modelo com MobileNetV2 pré-treinada no ImageNet, aumento de dados (rotação, zoom, inversão horizontal), otimizador Adam e EarlyStopping. Gera `user_recognition_model.keras` (melhor época) e `user_recognition_model_final.keras`.
- **Reconhecimento** — `reconhecimento_gui.py`: interface em Tkinter que abre a webcam, detecta o rosto e mostra o nome e a confiança da predição.
- **Classificação** — `classificacao.py`: variante que reconhece pela webcam e também detecta mãos com MediaPipe.

A pasta `TESTES/` guarda versões experimentais anteriores dos scripts (captura com `face_recognition`, treinamento de teste e classificação com embeddings).

## Como rodar

```bash
# 1. Criar e ativar o ambiente virtual
python -m venv meu_ambiente
# Windows:
meu_ambiente\Scripts\activate
# macOS / Linux:
source meu_ambiente/bin/activate

# 2. Instalar as dependências
pip install -r requirements.txt

# 3. Capturar imagens de um novo usuário
python app.py

# 4. Treinar o modelo (gera os arquivos .keras na pasta do projeto)
python treinamento.py

# 5. Iniciar o reconhecimento
python reconhecimento_gui.py
```

Requisitos: Python 3.12 e webcam. O Tkinter já acompanha o Python no Windows.

## Modelo treinado

Os arquivos `user_recognition_model.keras` e `user_recognition_model_final.keras` **não ficam no git** — são gerados por `treinamento.py` e estão no `.gitignore`. Depois de treinar, eles aparecem na pasta do projeto. Sem eles, o `reconhecimento_gui.py` avisa que o arquivo de modelo não foi encontrado.

## Dados de treino

As fotos em `dataset/` (uma pasta por usuário) e em `imagens/` são os dados locais de treino e ficam no repositório. Cada pasta dentro de `dataset/` é uma classe que o modelo aprende a reconhecer.

## Estrutura

```
app.py                  # captura de imagens (Tkinter + webcam)
treinamento.py          # treino com MobileNetV2
reconhecimento_gui.py   # reconhecimento em tempo real (Tkinter + webcam)
classificacao.py        # reconhecimento + detecção de mãos (MediaPipe)
dataset/                # fotos de treino, uma pasta por usuário
imagens/                # imagens salvas durante o reconhecimento
TESTES/                 # scripts experimentais anteriores
requirements.txt        # dependências com versões fixadas
```

## Licença

MIT — veja o arquivo `LICENSE`.
