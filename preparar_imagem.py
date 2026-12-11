"""Gera um PNG em escala de cinza com as dimensões da imagem de entrada."""

import argparse
from pathlib import Path

from PIL import Image


def converter(entrada: Path, saida: Path, niveis: int) -> tuple[int, int]:
    """Quantiza os tons entre preto e branco e retorna a largura e a altura."""
    maior_indice = niveis - 1
    tabela = []
    for intensidade in range(256):
        indice = (intensidade * maior_indice + 127) // 255
        tabela.append((indice * 255 + maior_indice // 2) // maior_indice)

    with Image.open(entrada) as imagem:
        resultado = imagem.convert("L").point(tabela)
        resultado.save(saida, format="PNG")
        return resultado.size


def main():
    parser = argparse.ArgumentParser(description="Converte uma imagem para cinza sem redimensionar.")
    parser.add_argument("entrada", type=Path, help="Imagem de entrada")
    parser.add_argument("saida", type=Path, help="Caminho do PNG de saída")
    parser.add_argument("--niveis", type=int, default=16, help="Número de níveis entre 2 e 256 (padrão: 16)")
    args = parser.parse_args()

    if not 2 <= args.niveis <= 256:
        parser.error("--niveis deve estar entre 2 e 256.")
    if args.saida.suffix.lower() != ".png":
        parser.error("Informe uma saída .png para preservar os níveis de cinza.")

    try:
        if args.saida.exists() and args.entrada.samefile(args.saida):
            parser.error("Escolha um caminho de saída diferente do original.")
        largura, altura = converter(args.entrada, args.saida, args.niveis)
    except OSError as erro:
        parser.exit(1, f"Falha ao converter a imagem: {erro}\n")

    print(f"{args.saida} | {largura} × {altura} pixels | até {args.niveis} níveis de cinza")


if __name__ == "__main__":
    main()
