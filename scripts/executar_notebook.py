"""Executa 1_quadras_tenis_sp.ipynb e salva as saídas no próprio arquivo."""
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("1_quadras_tenis_sp.ipynb", as_version=4)
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "1_quadras_tenis_sp.ipynb")
print("notebook executado")
