import json
import os
import shutil
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

PASTA_SILHUETAS = "silhuetas"
ARQUIVO_ZIP = "silhuetas.zip"
ARQUIVO_CATALOGO = "catalogo.json"
PASTA_TEMP = "_tmp_silhuetas"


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
)


def resolver_caminho_imagem(entrada_caminho: Any) -> Optional[str]:
    """Resolve o caminho de uma silhueta a partir de strings variadas no JSON."""
    if not entrada_caminho:
        return None

    bruto = str(entrada_caminho).strip().replace("\\", "/")
    candidatos = [
        bruto,
        os.path.normpath(bruto),
        os.path.join(PASTA_SILHUETAS, os.path.basename(bruto)),
    ]

    for cand in candidatos:
        if cand and os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand

    return None


def extrair_codigo_e_pagina(item: Dict[str, Any], caminho_img: str) -> Tuple[str, str]:
    """Extrai código do perfil e página de forma tolerante ao esquema do JSON."""
    possiveis_codigos = [
        item.get("codigo"),
        item.get("code"),
        item.get("perfil"),
        item.get("referencia"),
        item.get("id"),
    ]
    codigo = next((str(v).strip() for v in possiveis_codigos if v), "")

    possiveis_paginas = [
        item.get("pagina"),
        item.get("page"),
        item.get("p"),
    ]
    pagina = next((str(v).strip() for v in possiveis_paginas if v is not None and str(v).strip() != ""), "")

    base = os.path.splitext(os.path.basename(caminho_img))[0]
    if not codigo:
        codigo = base.split("_")[0] if "_" in base else base
    if not pagina and "_p" in base:
        try:
            parte_p = base.split("_p", 1)[1]
            pagina = parte_p.split("_", 1)[0]
        except Exception:
            pagina = ""

    return codigo, pagina


def ler_imagem_rgb(caminho_ou_bytes: Any) -> Optional[np.ndarray]:
    """Carrega imagem em RGB a partir de caminho em disco ou buffer/PIL/array."""
    if caminho_ou_bytes is None:
        return None

    if isinstance(caminho_ou_bytes, str):
        img_bgr = cv2.imread(caminho_ou_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if isinstance(caminho_ou_bytes, Image.Image):
        return np.array(caminho_ou_bytes.convert("RGB"))

    if isinstance(caminho_ou_bytes, np.ndarray):
        if caminho_ou_bytes.ndim == 2:
            return cv2.cvtColor(caminho_ou_bytes, cv2.COLOR_GRAY2RGB)
        if caminho_ou_bytes.shape[2] == 4:
            return cv2.cvtColor(caminho_ou_bytes, cv2.COLOR_RGBA2RGB)
        return caminho_ou_bytes.copy()

    try:
        pil_img = Image.open(caminho_ou_bytes).convert("RGB")
        return np.array(pil_img)
    except Exception:
        return None


def gerar_mascara_perfil(
    img_rgb: np.ndarray,
    fundo_escuro: bool = False,
    sensibilidade: int = 128,
    fechar_linhas: bool = True,
) -> np.ndarray:
    """Gera máscara binária com o perfil em branco (255) sobre fundo preto (0)."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    if fundo_escuro:
        _, mask = cv2.threshold(blur, sensibilidade, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(blur, sensibilidade, 255, cv2.THRESH_BINARY_INV)

    if fechar_linhas:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def extrair_contorno_principal(
    mask: np.ndarray,
    margem_px: int = 24,
    tamanho_alvo: int = 256,
) -> Optional[Dict[str, Any]]:
    """Extrai o maior contorno válido e normaliza em quadro centralizado com margem."""
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        contornos, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    h_img, w_img = mask.shape[:2]
    area_total = float(max(h_img * w_img, 1))

    # Filtra contornos microscópicos e quadros colados exatamente na borda inteira
    candidatos = []
    for cnt in contornos:
        area = cv2.contourArea(cnt)
        if area < 25.0:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w <= 2 or h <= 2:
            continue
        if w >= w_img * 0.98 and h >= h_img * 0.98:
            continue
        candidatos.append((area, cnt, (x, y, w, h)))

    if not candidatos:
        candidatos = [
            (cv2.contourArea(c), c, cv2.boundingRect(c))
            for c in contornos
            if cv2.contourArea(c) > 5.0
        ]
    if not candidatos:
        return None

    candidatos.sort(key=lambda item: item[0], reverse=True)
    area_raw, contorno_raw, (bx, by, bw, bh) = candidatos[0]

    recorte = mask[by : by + bh, bx : bx + bw]
    recorte_bordado = cv2.copyMakeBorder(
        recorte,
        margem_px,
        margem_px,
        margem_px,
        margem_px,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )

    h_b, w_b = recorte_bordado.shape[:2]
    escala = (tamanho_alvo - 2 * margem_px) / float(max(w_b, h_b, 1))
    novo_w = max(1, int(round(w_b * escala)))
    novo_h = max(1, int(round(h_b * escala)))

    redimensionada = cv2.resize(recorte_bordado, (novo_w, novo_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((tamanho_alvo, tamanho_alvo), dtype=np.uint8)
    off_x = (tamanho_alvo - novo_w) // 2
    off_y = (tamanho_alvo - novo_h) // 2
    canvas[off_y : off_y + novo_h, off_x : off_x + novo_w] = redimensionada

    contornos_norm, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos_norm:
        return None
    contorno_norm = max(contornos_norm, key=cv2.contourArea)

    area_norm = float(cv2.contourArea(contorno_norm))
    bbox_area_norm = float(max(novo_w * novo_h, 1))
    aspect_ratio = float(bw) / float(max(bh, 1))
    area_relativa = area_raw / area_total
    preenchimento_bbox = area_norm / bbox_area_norm

    return {
        "contorno": contorno_norm,
        "area_norm": area_norm,
        "aspect_ratio": aspect_ratio,
        "area_relativa": area_relativa,
        "preenchimento_bbox": preenchimento_bbox,
        "bbox": (bx, by, bw, bh),
        "canvas": canvas,
    }


@st.cache_data(show_spinner="Carregando catálogo e processando silhuetas...")
def carregar_base_catalogo(
    caminho_catalogo: str,
    pasta_silhuetas: str,
    assinatura_estado: Tuple[int, float],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Lê catalogo.json e pré-calcula geometria das silhuetas válidas."""
    avisos: List[str] = []

    if not os.path.isfile(caminho_catalogo):
        return [], [f"Arquivo '{caminho_catalogo}' não encontrado na raiz do projeto."]

    try:
        with open(caminho_catalogo, "r", encoding="utf-8") as f:
            dados = json.load(f)
    except Exception as exc:
        return [], [f"Erro ao ler '{caminho_catalogo}': {exc}"]

    if isinstance(dados, dict):
        itens_brutos = dados.get("perfis") or dados.get("itens") or dados.get("catalogo") or []
    elif isinstance(dados, list):
        itens_brutos = dados
    else:
        return [], [f"Formato inesperado em '{caminho_catalogo}'."]

    if not itens_brutos:
        return [], [f"Nenhum registro encontrado dentro de '{caminho_catalogo}'."]

    base_pronta: List[Dict[str, Any]] = []
    ausentes = 0

    for idx, item in enumerate(itens_brutos):
        if not isinstance(item, dict):
            continue

        campo_img = (
            item.get("silhueta")
            or item.get("imagem")
            or item.get("arquivo")
            or item.get("caminho")
            or item.get("path")
            or item.get("img")
        )
        caminho_resolvido = resolver_caminho_imagem(campo_img)

        if not caminho_resolvido:
            ausentes += 1
            continue

        img_rgb = ler_imagem_rgb(caminho_resolvido)
        if img_rgb is None:
            continue

        # Silhuetas do catálogo costumam ter desenho escuro em fundo claro
        mascara = gerar_mascara_perfil(img_rgb, fundo_escuro=False, sensibilidade=180, fechar_linhas=True)
        feat = extrair_contorno_principal(mascara)
        if feat is None:
            mascara_alt = gerar_mascara_perfil(img_rgb, fundo_escuro=True, sensibilidade=80, fechar_linhas=True)
            feat = extrair_contorno_principal(mascara_alt)
        if feat is None:
            continue

        codigo, pagina = extrair_codigo_e_pagina(item, caminho_resolvido)
        descricao = str(
            item.get("descricao")
            or item.get("nome")
            or item.get("linha")
            or item.get("familia")
            or ""
        ).strip()

        base_pronta.append(
            {
                "indice": idx,
                "codigo": codigo,
                "pagina": pagina,
                "descricao": descricao,
                "caminho_imagem": caminho_resolvido,
                "contorno": feat["contorno"],
                "aspect_ratio": feat["aspect_ratio"],
                "area_relativa": feat["area_relativa"],
                "preenchimento_bbox": feat["preenchimento_bbox"],
                "canvas": feat["canvas"],
                "bruto": item,
            }
        )

    if not base_pronta:
        avisos.append(
            f"Nenhuma imagem válida encontrada em '{pasta_silhuetas}/' para os itens de '{caminho_catalogo}'."
        )
    elif ausentes > 0:
        avisos.append(
            f"{len(base_pronta)} perfis carregados ({ausentes} registros sem imagem correspondente em '{pasta_silhuetas}/')."
        )

    return base_pronta, avisos


def calcular_similaridade(
    entrada_feat: Dict[str, Any],
    candidato: Dict[str, Any],
) -> Dict[str, float]:
    """Calcula score combinado (menor = mais parecido) via matchShapes, proporção e área."""
    shape_dist = float(
        cv2.matchShapes(
            entrada_feat["contorno"],
            candidato["contorno"],
            cv2.CONTOURS_MATCH_I1,
            0.0,
        )
    )

    ar_in = max(entrada_feat["aspect_ratio"], 1e-4)
    ar_ref = max(candidato["aspect_ratio"], 1e-4)
    diff_aspecto = abs(ar_in - ar_ref) / max(ar_in, ar_ref)

    area_in = max(entrada_feat["area_relativa"], 1e-4)
    area_ref = max(candidato["area_relativa"], 1e-4)
    diff_area = abs(area_in - area_ref) / max(area_in, area_ref)

    score_total = (shape_dist * 1.0) + (diff_aspecto * 0.45) + (diff_area * 0.25)

    return {
        "score": score_total,
        "match_shapes": shape_dist,
        "diff_aspecto": diff_aspecto,
        "diff_area": diff_area,
    }


def desenhar_deteccao(img_rgb: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """Desenha caixa delimitadora verde sobre a imagem capturada/enviada."""
    out = img_rgb.copy()
    x, y, w, h = bbox
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 90), 3)
    return out


def main() -> None:
    st.title("Identificador de Perfis - Perfisud")
    st.caption("Comparação de contornos geométricos contra o catálogo de silhuetas.")

    # Assinatura de estado para invalidar cache se arquivos mudarem
    qtd_png = 0
    if os.path.isdir(PASTA_SILHUETAS):
        qtd_png = sum(1 for f in os.listdir(PASTA_SILHUETAS) if f.lower().endswith(".png"))
    mtime_cat = os.path.getmtime(ARQUIVO_CATALOGO) if os.path.isfile(ARQUIVO_CATALOGO) else 0.0

    base_catalogo, avisos = carregar_base_catalogo(
        ARQUIVO_CATALOGO,
        PASTA_SILHUETAS,
        (qtd_png, mtime_cat),
    )

    for msg in avisos:
        st.info(msg)

    if not base_catalogo:
        st.error(
            "Não encontrei o 'catalogo.json' ou as imagens válidas na pasta 'silhuetas/'."
        )
        st.stop()

    with st.sidebar:
        st.header("Ajustes de captura e contorno")
        fundo_escuro = st.checkbox(
            "Fundo escuro / perfil claro",
            value=False,
            help="Marque apenas se a foto tiver fundo escuro uniforme e o perfil claro/iluminado.",
        )
        sensibilidade = st.slider(
            "Limiar de brilho (threshold)",
            min_value=20,
            max_value=235,
            value=135,
            step=5,
        )
        fechar_linhas = st.checkbox(
            "Fechar pequenas falhas no contorno",
            value=True,
        )
        top_n = st.slider(
            "Quantidade de resultados",
            min_value=1,
            max_value=12,
            value=5,
        )
        st.markdown("---")
        st.write(f"Perfis indexados: **{len(base_catalogo)}**")

    col_esq, col_dir = st.columns([1.15, 1.0], gap="large")

    img_capturada: Optional[np.ndarray] = None

    with col_esq:
        st.subheader("1. Enviar imagem ou usar câmera")
        aba_upload, aba_camera = st.tabs(["Galeria / Arquivo", "Câmera"])

        with aba_upload:
            arquivo_up = st.file_uploader(
                "Escolha uma foto ou desenho do perfil",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if arquivo_up is not None:
                img_capturada = ler_imagem_rgb(arquivo_up)

        with aba_camera:
            foto_cam = st.camera_input("Capturar perfil pela câmera")
            if foto_cam is not None:
                img_capturada = ler_imagem_rgb(foto_cam)

        if img_capturada is not None:
            mascara_user = gerar_mascara_perfil(
                img_capturada,
                fundo_escuro=fundo_escuro,
                sensibilidade=sensibilidade,
                fechar_linhas=fechar_linhas,
            )
            feat_user = extrair_contorno_principal(mascara_user)

            if feat_user is None:
                st.warning("Não foi possível isolar um contorno nítido. Ajuste o limiar ou o fundo.")
                st.image(img_capturada, caption="Imagem original", use_container_width=True)
            else:
                img_marcada = desenhar_deteccao(img_capturada, feat_user["bbox"])
                st.image(img_marcada, caption="Contorno detectado", use_container_width=True)

                c_mask, c_norm = st.columns(2)
                with c_mask:
                    st.image(mascara_user, caption="Máscara binária", use_container_width=True)
                with c_norm:
                    st.image(feat_user["canvas"], caption="Silhueta normalizada", use_container_width=True)

    with col_dir:
        st.subheader("2. Candidatos mais próximos")

        if img_capturada is None:
            st.write("Envie uma imagem ou tire uma foto à esquerda para comparar com o catálogo.")
        elif feat_user is None:
            st.write("Aguardando contorno válido na imagem de entrada.")
        else:
            resultados = []
            for cand in base_catalogo:
                metricas = calcular_similaridade(feat_user, cand)
                resultados.append({**cand, **metricas})

            resultados.sort(key=lambda r: r["score"])
            top_matches = resultados[:top_n]

            for pos, item in enumerate(top_matches, start=1):
                titulo = f"#{pos} — Código: {item['codigo']}"
                if item["pagina"]:
                    titulo += f" (Pág. {item['pagina']})"

                with st.container(border=True):
                    col_img, col_info = st.columns([0.45, 0.55])
                    with col_img:
                        img_ref = ler_imagem_rgb(item["caminho_imagem"])
                        if img_ref is not None:
                            st.image(img_ref, use_container_width=True)
                    with col_info:
                        st.markdown(f"**{titulo}**")
                        if item["descricao"]:
                            st.caption(item["descricao"])
                        st.write(f"Score: `{item['score']:.4f}`")
                        st.write(f"matchShapes: `{item['match_shapes']:.4f}`")
                        st.write(f"Diferença de aspecto: `{item['diff_aspecto']:.2%}`")
                        st.write(f"Diferença de área: `{item['diff_area']:.2%}`")


if __name__ == "__main__":
    main()
