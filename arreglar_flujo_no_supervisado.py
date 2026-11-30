import ast
import base64
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

from orangewidget.utils.filedialogs import RecentPath

RAIZ = Path(__file__).resolve().parent
ARCHIVO = RAIZ / "limpiezaorangenosupervisadoK-Means.ows"

arbol = ET.parse(ARCHIVO)
raiz = arbol.getroot()
propiedades = raiz.find("node_properties")


def cargar(propiedad):
    texto = propiedad.text.strip()
    if propiedad.get("format") == "pickle":
        return pickle.loads(base64.b64decode(texto))
    return ast.literal_eval(texto)


def guardar(propiedad, datos):
    if propiedad.get("format") == "pickle":
        propiedad.text = base64.b64encode(
            pickle.dumps(datos, protocol=pickle.HIGHEST_PROTOCOL)
        ).decode("ascii")
    else:
        propiedad.text = repr(datos)


archivos = {
    "7": "Internet Accesos Tecnologias Provincias .csv",
    "11": "c2022_tp_c_resumen.csv",
}
for propiedad in propiedades:
    nodo = propiedad.get("node_id")
    if nodo in archivos:
        datos = cargar(propiedad)
        nombre = archivos[nodo]
        ruta = RAIZ / nombre
        datos["recent_paths"] = [
            RecentPath(
                str(ruta).replace("\\", "/"),
                "basedir",
                nombre,
                nombre,
                "",
                None,
            )
        ]
        datos["url"] = str(ruta).replace("\\", "/")
        guardar(propiedad, datos)
    elif nodo == "13":
        datos = cargar(propiedad)
        datos["scriptText"] = datos["scriptLibrary"][0]["script"]
        guardar(propiedad, datos)

ET.indent(arbol, space="\t")
arbol.write(ARCHIVO, encoding="utf-8", xml_declaration=True)
print(f"Flujo no supervisado actualizado: {ARCHIVO}")
