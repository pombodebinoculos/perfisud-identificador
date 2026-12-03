import json
import os
import shutil
import zipfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_JSON = os.path.join(BASE_DIR, "catalogo.json")
PASTA_SILHUETAS = os.path.join(BASE_DIR, "silhuetas")
ARQUIVO_ZIP = os.path.join(BASE_DIR, "silhuetas.zip")
PASTA_TEMP = os.path.join(BASE_DIR, "_tmp_silhuetas")


def preparar_silhuetas_zip() -> None:
    """Extrai silhuetas.zip para silhuetas/ caso a pasta ainda não exista."""
    if os.path.isdir(PASTA_SILHUETAS):
        return
    if not os.path.isfile(ARQUIVO_ZIP):
        return

    shutil.rmtree(PASTA_TEMP, ignore_errors=True)
    os.makedirs(PASTA_TEMP, exist_ok=True)

    try:
        with zipfile.ZipFile(ARQUIVO_ZIP, "r") as zf:
            zf.extractall(PASTA_TEMP)

        os.makedirs(PASTA_SILHUETAS, exist_ok=True)
        for raiz, _, arquivos in os.walk(PASTA_TEMP):
            for nome_arq in arquivos:
                if nome_arq.lower().endswith(".png"):
                    origem = os.path.join(raiz, nome_arq)
                    destino = os.path.join(PASTA_SILHUETAS, nome_arq)
                    if not os.path.exists(destino):
                        shutil.move(origem, destino)
    finally:
        shutil.rmtree(PASTA_TEMP, ignore_errors=True)


preparar_silhuetas_zip()

st.set_page_config(
    page_title="Identificador de Perfis - Perfisud",
    layout="wide",
    page_icon="🔧",
)


def resolver_caminho_imagem(caminho_raw: str) -> str:
    """Resolve o caminho da imagem tanto em execução local quanto na nuvem."""
    if not caminho_raw:
        return ""

    limpo = str(caminho_raw).strip().replace("\\", "/")
    candidatos = [
        limpo,
        os.path.join(BASE_DIR, limpo),
        os.path.join(PASTA_SILHUETAS, os.path.basename(limpo)),
    ]

    for cand in candidatos:
        if cand and os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand

    return ""


def recortar_manual(
    img_rgb: np.ndarray,
    centro_x_pct: int = 50,
    centro_y_pct: int = 50,
    largura_pct: int = 80,
    altura_pct: int = 80,
):
    """Recorta uma caixa manual ajustável e devolve (recorte_rgb, (x1, y1, x2, y2))."""
    h, w = img_rgb.shape[:2]

    rec_w = max(20, min(w, int(round(w * (largura_pct / 100.0)))))
    rec_h = max(20, min(h, int(round(h * (altura_pct / 100.0)))))

    cx = int(round(w * (centro_x_pct / 100.0)))
    cy = int(round(h * (centro_y_pct / 100.0)))

    x1 = max(0, min(w - rec_w, cx - rec_w // 2))
    y1 = max(0, min(h - rec_h, cy - rec_h // 2))
    x2 = min(w, x1 + rec_w)
    y2 = min(h, y1 + rec_h)

    return img_rgb[y1:y2, x1:x2], (x1, y1, x2, y2)


def remover_fundo_simples(
    img_rgb: np.ndarray,
    tipo_fundo: str = "Fundo claro",
    tolerancia: int = 35,
) -> np.ndarray:
    """Remove fundo claro ou escuro da imagem, deixando o perfil sobre fundo neutro limpo."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    if tipo_fundo == "Fundo claro":
        # Pixels mais escuros que (255 - tolerancia) viram objeto; o resto vira fundo branco
        corte = max(10, 255 - tolerancia)
        mascara_obj = (blur < corte).astype(np.uint8) * 255
        fundo_cor = np.full_like(img_rgb, 255)
    else:
        # Pixels mais claros que tolerancia viram objeto; o resto vira fundo preto
        corte = min(245, tolerancia)
        mascara_obj = (blur > corte).astype(np.uint8) * 255
        fundo_cor = np.zeros_like(img_rgb)

    kernel = np.ones((5, 5), np.uint8)
    mascara_obj = cv2.morphologyEx(mascara_obj, cv2.MORPH_OPEN, kernel, iterations=1)
    mascara_obj = cv2.morphologyEx(mascara_obj, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Mantém apenas o maior componente conectado se existir
    contornos, _ = cv2.findContours(mascara_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        maior = max(contornos, key=cv2.contourArea)
        if cv2.contourArea(maior) > 150:
            mascara_limpa = np.zeros_like(mascara_obj)
            cv2.drawContours(mascara_limpa, [maior], -1, 255, thickness=-1)
            mascara_obj = mascara_limpa

    alpha = (mascara_obj > 0)[:, :, None]
    return np.where(alpha, img_rgb, fundo_cor)


def extrair_maior_contorno(img_gray, inverter=True, preencher=True):
    """
    Extrai o contorno externo da peça (evita pegar só o buraco interno).
    """
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)

    if inverter:
        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            51,
            8,
        )
    else:
        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            51,
            8,
        )

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contornos:
        return None, thresh

    maior = max(contornos, key=cv2.contourArea)

    if cv2.contourArea(maior) < 200:
        return None, thresh

    if preencher:
        h, w = thresh.shape
        mascara = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mascara, [maior], -1, 255, thickness=-1)

        contornos2, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contornos2:
            maior = max(contornos2, key=cv2.contourArea)

    return maior, thresh


def normalizar_contorno(contorno, tamanho=250):
    """Redimensiona e centraliza o contorno em um quadro padrão."""
    if contorno is None or len(contorno) < 5:
        return contorno, 0.0

    x, y, w, h = cv2.boundingRect(contorno)
    if w <= 0 or h <= 0:
        return contorno, 0.0

    margem = 20
    util = max(tamanho - 2 * margem, 1)
    escala = util / float(max(w, h))

    pts = contorno.astype(np.float32).copy()
    pts[:, 0, 0] = (pts[:, 0, 0] - x) * escala + margem
    pts[:, 0, 1] = (pts[:, 0, 1] - y) * escala + margem

    contorno_norm = pts.astype(np.int32)
    area_norm = float(cv2.contourArea(contorno_norm))
    return contorno_norm, area_norm


@st.cache_data
def carregar_banco(assinatura_estado):
    if not os.path.exists(ARQUIVO_JSON):
        return []

    with open(ARQUIVO_JSON, "r", encoding="utf-8") as f:
        dados = json.load(f)

    if isinstance(dados, dict):
        itens = dados.get("perfis") or dados.get("itens") or dados.get("catalogo") or []
    elif isinstance(dados, list):
        itens = dados
    else:
        return []

    banco_processado = []
    for item in itens:
        if not isinstance(item, dict):
            continue

        caminho_raw = (
            item.get("imagem")
            or item.get("silhueta")
            or item.get("arquivo")
            or item.get("caminho")
            or ""
        )
        caminho = resolver_caminho_imagem(caminho_raw)
        if not caminho:
            continue

        img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        contorno, _ = extrair_maior_contorno(img, inverter=True, preencher=True)
        if contorno is None:
            continue

        _, (w, h), _ = cv2.minAreaRect(contorno)
        razao = max(w, h) / (min(w, h) + 1e-5)
        contorno_norm, area_norm = normalizar_contorno(contorno)

        item_proc = dict(item)
        item_proc["imagem_resolvida"] = caminho
        item_proc["contorno"] = contorno
        item_proc["contorno_norm"] = contorno_norm
        item_proc["area_norm"] = area_norm
        item_proc["razao_aspecto"] = razao
        banco_processado.append(item_proc)

    return banco_processado


# ====================== INTERFACE ======================

st.title("Identificador Visual de Perfis — Perfisud")

qtd_png = 0
if os.path.isdir(PASTA_SILHUETAS):
    qtd_png = sum(1 for f in os.listdir(PASTA_SILHUETAS) if f.lower().endswith(".png"))
mtime_json = os.path.getmtime(ARQUIVO_JSON) if os.path.isfile(ARQUIVO_JSON) else 0.0

banco = carregar_banco((qtd_png, mtime_json))

if not banco:
    st.error("Não encontrei o arquivo `catalogo.json` ou as imagens. Verifique se está tudo na pasta certa.")
    st.stop()

st.caption(f"Banco carregado com **{len(banco)}** desenhos de perfis.")

with st.sidebar:
    st.header("Ajustes")

    linhas_disponiveis = ["TODAS"] + sorted(list({str(item.get("linha", "Sem linha")) for item in banco}))
    linha_filtro = st.selectbox("Filtrar por Linha", linhas_disponiveis)

    modo_fundo = st.radio(
        "Tipo de fundo da foto:",
        ["Perfil escuro / fundo claro", "Perfil claro / fundo escuro"],
        index=0,
    )
    inverter_foto = modo_fundo.startswith("Perfil escuro")

    qtd_resultados = st.slider("Quantos resultados mostrar", 3, 10, 5)

    st.subheader("Área de corte manual")
    largura_corte = st.slider("Largura do corte (%)", 20, 100, 80, step=5)
    altura_corte = st.slider("Altura do corte (%)", 20, 100, 80, step=5)
    pos_x_corte = st.slider("Posição horizontal X (%)", 10, 90, 50, step=5)
    pos_y_corte = st.slider("Posição vertical Y (%)", 10, 90, 50, step=5)

    st.subheader("Remoção de fundo")
    tirar_fundo = st.checkbox("Limpar fundo automaticamente", value=False)
    tipo_fundo_limpeza = st.radio(
        "Fundo a remover:",
        ["Fundo claro", "Fundo escuro"],
        index=0,
        disabled=not tirar_fundo,
    )
    tolerancia_fundo = st.slider(
        "Tolerância de fundo",
        min_value=10,
        max_value=120,
        value=35,
        step=5,
        disabled=not tirar_fundo,
    )

aba_camera, aba_busca = st.tabs(["Identificar por Foto", "Busca por Código"])

# ====================== ABA DE FOTO ======================
with aba_camera:
    col1, col2 = st.columns(2)

    with col1:
        fonte = st.radio("Origem da imagem:", ["Câmera", "Enviar arquivo"], horizontal=True)

        if fonte == "Câmera":
            arquivo_foto = st.camera_input("Aponte para a ponta do perfil")
        else:
            arquivo_foto = st.file_uploader("Escolha a foto", type=["jpg", "jpeg", "png", "webp"])

    if arquivo_foto is not None:
        pil_img = Image.open(arquivo_foto).convert("RGB")
        img_np = np.array(pil_img)

        img_recorte, (x1, y1, x2, y2) = recortar_manual(
            img_np,
            centro_x_pct=pos_x_corte,
            centro_y_pct=pos_y_corte,
            largura_pct=largura_corte,
            altura_pct=altura_corte,
        )

        img_processada = img_recorte.copy()
        if tirar_fundo:
            img_processada = remover_fundo_simples(
                img_processada,
                tipo_fundo=tipo_fundo_limpeza,
                tolerancia=tolerancia_fundo,
            )

        img_gray = cv2.cvtColor(img_processada, cv2.COLOR_RGB2GRAY)

        contorno_foto, mascara_foto = extrair_maior_contorno(
            img_gray, inverter=inverter_foto, preencher=True
        )

        with col1:
            foto_com_caixa = img_np.copy()
            cv2.rectangle(foto_com_caixa, (x1, y1), (x2, y2), (255, 200, 0), 4)
            st.image(foto_com_caixa, caption="Caixa de corte na foto", use_container_width=True)

        with col2:
            st.write("**Imagem tratada e contorno detectado:**")
            visual_recorte = img_processada.copy()
            if contorno_foto is not None:
                cv2.drawContours(visual_recorte, [contorno_foto], -1, (0, 255, 0), 3)
            st.image(visual_recorte, use_container_width=True)
            st.image(mascara_foto, caption="Máscara usada na comparação", use_container_width=True)

        if contorno_foto is None:
            st.warning("Não consegui isolar o perfil. Ajuste a caixa de corte, remoção de fundo ou iluminação.")
        else:
            contorno_foto_norm, area_foto = normalizar_contorno(contorno_foto)
            _, (wf, hf), _ = cv2.minAreaRect(contorno_foto)
            razao_foto = max(wf, hf) / (min(wf, hf) + 1e-5)

            candidatos = []

            for item in banco:
                if linha_filtro != "TODAS" and str(item.get("linha", "")) != linha_filtro:
                    continue

                contorno_item_norm = item.get("contorno_norm")
                if contorno_item_norm is None:
                    continue

                dist_forma = cv2.matchShapes(
                    contorno_foto_norm,
                    contorno_item_norm,
                    cv2.CONTOURS_MATCH_I2,
                    0.0,
                )

                diff_razao = abs(razao_foto - item["razao_aspecto"])

                area_item = item.get("area_norm", 0.0)
                diff_area = abs(area_foto - area_item) / max(area_foto, area_item, 1e-5)

                score = (dist_forma * 1.5) + (diff_razao * 0.3) + (diff_area * 0.2)

                candidatos.append((score, item))

            candidatos.sort(key=lambda x: x[0])

            st.divider()
            st.subheader(f"Top {qtd_resultados} mais parecidos")

            for rank, (score, item) in enumerate(candidatos[:qtd_resultados], start=1):
                with st.container(border=True):
                    c1, c2 = st.columns([1, 2])

                    with c1:
                        img_ref = item.get("imagem_resolvida", "")
                        if img_ref and os.path.exists(img_ref):
                            st.image(img_ref, use_container_width=True)

                    with c2:
                        st.markdown(f"### #{rank} — **{item.get('codigo', 'Sem código')}**")
                        st.write(f"**Linha:** {item.get('linha', 'N/A')}")
                        st.write(f"**Página:** {item.get('pagina', 'N/A')}")
                        if item.get("peso_kg_m"):
                            st.write(f"**Peso:** {item['peso_kg_m']} kg/m")
                        st.caption(f"Diferença: {score:.4f} (quanto menor, melhor)")

# ====================== ABA DE BUSCA ======================
with aba_busca:
    termo = st.text_input("Digite o código, linha ou palavra-chave:").strip().upper()

    if termo:
        filtrados = [
            it
            for it in banco
            if termo in str(it.get("codigo", "")).upper()
            or termo in str(it.get("linha", "")).upper()
            or termo in str(it.get("descricao", "")).upper()
        ]

        st.write(f"**{len(filtrados)}** resultados encontrados:")

        for it in filtrados[:40]:
            with st.container(border=True):
                c1, c2 = st.columns([1, 3])
                with c1:
                    img_ref = it.get("imagem_resolvida", "")
                    if img_ref and os.path.exists(img_ref):
                        st.image(img_ref, use_container_width=True)
                with c2:
                    st.markdown(f"**{it.get('codigo', '')}** — Página {it.get('pagina', '')}")
                    st.write(f"Linha: {it.get('linha', 'N/A')}")
                    if it.get("peso_kg_m"):
                        st.write(f"Peso: {it['peso_kg_m']} kg/m")
                    if it.get("descricao"):
                        st.caption(it["descricao"])
