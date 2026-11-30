import os
import shutil
import zipfile

if not os.path.exists("silhuetas") and os.path.exists("silhuetas.zip"):
    with zipfile.ZipFile("silhuetas.zip", "r") as z:
        z.extractall("_tmp_silhuetas")

    os.makedirs("silhuetas", exist_ok=True)
    for raiz, _, arquivos in os.walk("_tmp_silhuetas"):
        for arq in arquivos:
            if arq.lower().endswith(".png"):
                origem = os.path.join(raiz, arq)
                destino = os.path.join("silhuetas", arq)
                if not os.path.exists(destino):
                    shutil.move(origem, destino)

    shutil.rmtree("_tmp_silhuetas", ignore_errors=True)
st.set_page_config(page_title="Identificador de Perfis - Perfisud", layout="wide")

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_JSON = os.path.join(PASTA_BASE, "catalogo.json")


def resolver_caminho_imagem(caminho):
    if not caminho:
        return ""
    if os.path.isabs(caminho):
        return caminho
    return os.path.join(PASTA_BASE, caminho)


def extrair_maior_contorno(img_gray, limiar=130, inverter=True, preencher=False):
    """
    Combina suavização, threshold adaptativo + ajuste de sensibilidade (limiar)
    e extração do maior contorno com preenchimento opcional.
    """
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # Usa o limiar do slider para ajustar o offset do threshold adaptativo
    # limiar em torno de 125 -> offset próximo de 8; mais baixo = mais sensível
    offset = int(np.clip((limiar - 125) * 0.15 + 8, -15, 25))
    tipo_thresh = cv2.THRESH_BINARY_INV if inverter else cv2.THRESH_BINARY

    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        tipo_thresh,
        51,
        offset,
    )

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None, thresh

    maior = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(maior) < 300:
        return None, thresh

    mascara_final = thresh
    if preencher:
        h, w = thresh.shape
        mascara_solida = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mascara_solida, [maior], -1, 255, thickness=-1)
        contornos2, _ = cv2.findContours(mascara_solida, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contornos2:
            maior = max(contornos2, key=cv2.contourArea)
            mascara_final = mascara_solida

    return maior, mascara_final


def normalizar_contorno(contorno, tamanho=200):
    """Redimensiona o contorno para um tamanho padrão de referência."""
    if contorno is None or len(contorno) < 5:
        return contorno

    rect = cv2.minAreaRect(contorno)
    box = cv2.boxPoints(rect)

    w = np.linalg.norm(box[0] - box[1])
    h = np.linalg.norm(box[1] - box[2])
    maior_lado = max(w, h)

    if maior_lado <= 1e-5:
        return contorno

    escala = tamanho / maior_lado
    contorno_norm = contorno.astype(np.float32) * escala
    return contorno_norm.astype(np.int32)


@st.cache_data
def carregar_banco():
    if not os.path.exists(ARQUIVO_JSON):
        return []

    with open(ARQUIVO_JSON, "r", encoding="utf-8") as f:
        dados = json.load(f)

    banco_processado = []
    for item in dados:
        caminho_abs = resolver_caminho_imagem(item.get("imagem", ""))
        if not caminho_abs or not os.path.exists(caminho_abs):
            continue

        img = cv2.imread(caminho_abs, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        contorno, _ = extrair_maior_contorno(img, limiar=135, inverter=True, preencher=False)
        if contorno is not None and len(contorno) >= 5:
            rect = cv2.minAreaRect(contorno)
            (_, (w, h), _) = rect
            lado_maior = max(w, h)
            lado_menor = max(min(w, h), 1e-5)
            razao = lado_maior / lado_menor

            item_copia = dict(item)
            item_copia["imagem_abs"] = caminho_abs
            item_copia["contorno"] = contorno
            item_copia["contorno_norm"] = normalizar_contorno(contorno, tamanho=200)
            item_copia["razao_aspecto"] = razao
            item_copia["complexidade"] = len(contorno)
            banco_processado.append(item_copia)

    return banco_processado


st.title("Identificador Visual de Perfis — Perfisud")

banco = carregar_banco()
if not banco:
    st.error("Não encontrei o 'catalogo.json' ou as imagens válidas na pasta 'silhuetas/'.")
    st.stop()

st.caption(f"Banco carregado com **{len(banco)}** perfis válidos.")

with st.sidebar:
    st.header("Ajustes da Foto")
    linhas_disponiveis = ["TODAS"] + sorted(list({item["linha"] for item in banco if item.get("linha")}))
    linha_filtro = st.selectbox("Filtrar por Linha (opcional)", linhas_disponiveis)

    modo_fundo = st.radio(
        "Cor do corte na foto:",
        ["Perfil escuro / fundo claro", "Perfil brilhante / fundo escuro"],
        index=0,
    )
    inverter_foto = modo_fundo.startswith("Perfil escuro")
    preencher_silhueta = st.checkbox("Preencher silhueta interna", value=False)
    limiar_foto = st.slider("Sensibilidade do contraste", 40, 220, 125)
    qtd_resultados = st.slider("Quantos candidatos mostrar", 3, 10, 6)

aba_camera, aba_busca = st.tabs(["Identificar por Foto", "Busca Rápida por Código / Página"])

with aba_camera:
    col_entrada, col_preview = st.columns([1, 1])

    with col_entrada:
        fonte = st.radio("Origem da imagem:", ["Câmera do Celular", "Enviar Foto da Galeria"], horizontal=True)
        arquivo_foto = (
            st.camera_input("Aponte para o corte do alumínio")
            if fonte == "Câmera do Celular"
            else st.file_uploader("Escolha uma foto do perfil", type=["jpg", "jpeg", "png", "webp"])
        )

    if arquivo_foto is not None:
        pil_img = Image.open(arquivo_foto).convert("RGB")
        img_np = np.array(pil_img)
        img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        contorno_foto, mascara_foto = extrair_maior_contorno(
            img_gray,
            limiar=limiar_foto,
            inverter=inverter_foto,
            preencher=preencher_silhueta,
        )

        with col_preview:
            st.write("**O que o sistema enxergou (silhueta isolada):**")
            visual_debug = cv2.cvtColor(mascara_foto, cv2.COLOR_GRAY2RGB)
            if contorno_foto is not None:
                cv2.drawContours(visual_debug, [contorno_foto], -1, (0, 255, 0), 3)
            st.image(visual_debug, use_container_width=True)

        if contorno_foto is None or len(contorno_foto) < 5:
            st.warning("Não consegui isolar o perfil na foto. Mexa na sensibilidade ou melhore o fundo atrás do corte.")
        else:
            contorno_foto_norm = normalizar_contorno(contorno_foto, tamanho=200)
            _, (wf, hf), _ = cv2.minAreaRect(contorno_foto)
            razao_foto = max(wf, hf) / max(min(wf, hf), 1e-5)
            complexidade_foto = len(contorno_foto)

            candidatos = []
            for item in banco:
                if linha_filtro != "TODAS" and item.get("linha") != linha_filtro:
                    continue

                caminho_img = item.get("imagem_abs", "")
                if not caminho_img or not os.path.exists(caminho_img):
                    continue

                dist_forma = cv2.matchShapes(
                    contorno_foto_norm,
                    item["contorno_norm"],
                    cv2.CONTOURS_MATCH_I2,
                    0.0,
                )

                diff_razao = abs(razao_foto - item["razao_aspecto"])

                complexidade_item = max(item.get("complexidade", 1), 1)
                maior_comp = max(complexidade_foto, complexidade_item, 1)
                diff_complex = abs(complexidade_foto - complexidade_item) / maior_comp

                score_total = (dist_forma * 1.0) + (diff_razao * 0.25) + (diff_complex * 0.1)
                candidatos.append((score_total, dist_forma, diff_razao, diff_complex, item))

            candidatos.sort(key=lambda x: x[0])

            st.divider()
            st.subheader(f"Top {qtd_resultados} Perfis Mais Parecidos")

            for rank, (score, d_forma, d_razao, d_comp, item) in enumerate(candidatos[:qtd_resultados], start=1):
                with st.container(border=True):
                    c1, c2 = st.columns([1, 2])
                    with c1:
                        st.image(item["imagem_abs"], caption=f"Catálogo — Pág. {item['pagina']}", use_container_width=True)
                    with c2:
                        st.markdown(f"### #{rank} — **{item['codigo']}**")
                        st.write(f"**Linha:** {item.get('linha', 'N/A')}")
                        st.write(f"**Página do PDF:** {item.get('pagina', 'N/A')}")
                        if item.get("peso_kg_m"):
                            st.write(f"**Peso nominal:** {item['peso_kg_m']} Kg/m")
                        if item.get("descricao"):
                            st.caption(f"Texto extraído: {item['descricao']}")
                        st.caption(
                            f"Score: {score:.4f} (forma: {d_forma:.3f} | proporção: {d_razao:.3f} | complexidade: {d_comp:.3f})"
                        )

with aba_busca:
    termo = st.text_input("Buscar por código, linha ou palavra-chave (ex: VZ-024, DELUXE, Marco):").strip().upper()
    if termo:
        filtrados = [
            it for it in banco
            if os.path.exists(it.get("imagem_abs", "")) and (
                termo in it.get("codigo", "").upper()
                or termo in it.get("linha", "").upper()
                or termo in it.get("descricao", "").upper()
            )
        ]
        st.write(f"**{len(filtrados)}** resultados encontrados:")
        for it in filtrados[:30]:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                with c1:
                    st.image(it["imagem_abs"], use_container_width=True)
                with c2:
                    st.markdown(f"**{it['codigo']}** — Pág. {it['pagina']} ({it.get('linha', '')})")
                    if it.get("peso_kg_m"):
                        st.write(f"Peso: {it['peso_kg_m']} Kg/m")
                    st.caption(it.get("descricao", ""))
