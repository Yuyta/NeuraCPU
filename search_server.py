"""NeuraCPU の検索サーバーの起動口。本体は neuracpu/search_server.py。

他のアプリ（例: PiCar-X）は、このファイルを `<NeuraCPU>/search_server.py` として
NeuraCPU の仮想環境の Python で直接起動する。場所・引数・HTTP の形を変えないこと。
"""
from neuracpu.search_server import main


if __name__ == "__main__":
    main()
