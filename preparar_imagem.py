"""Gera um PNG em escala de cinza com as dimensões da imagem de entrada."""

import argparse
from pathlib import Path

from PIL import Image


def niveis_de_cinza(niveis: int) -> list[int]:
    """Retorna os tons uniformemente espaçados entre preto e branco."""
    if not 2 <= niveis <= 256:
        raise ValueError("O número de níveis deve estar entre 2 e 256.")
    maior_indice = niveis - 1
    return [(indice * 255 + maior_indice // 2) // maior_indice for indice in range(niveis)]


def quantizar(imagem: Image.Image, niveis: int) -> Image.Image:
    tons = niveis_de_cinza(niveis)
    tabela = [tons[(intensidade * (niveis - 1) + 127) // 255] for intensidade in range(256)]
    return imagem.convert("L").point(tabela)


def converter(entrada: Path, saida: Path, niveis: int) -> tuple[int, int]:
    """Quantiza os tons e retorna a largura e a altura."""
    with Image.open(entrada) as imagem:
        resultado = quantizar(imagem, niveis)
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
