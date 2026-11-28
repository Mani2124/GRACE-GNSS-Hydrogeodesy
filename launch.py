"""Run with the existing virtual environment; changes apply to this process only."""
import os
import sys
from pathlib import Path
root = Path(__file__).resolve().parent
os.chdir(root)
# Anaconda's encodings folder must not be a top-level import directory.
sys.path[:] = [p for p in sys.path if Path(p).name.lower() != 'encodings']
if 'idna' in sys.modules and not hasattr(sys.modules['idna'], 'IDNAError'):
    del sys.modules['idna']
import certifi
cert = certifi.where()
if not Path(cert).is_file():
    raise RuntimeError('certifi CA bundle missing in virtual environment')
for key in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'PIP_CERT'):
    if not Path(os.environ.get(key, '')).is_file():
        os.environ[key] = cert
for key in ('PROJ_DATA', 'PROJ_LIB', 'GDAL_DATA'):
    os.environ.pop(key, None)
import pyproj
proj = Path(pyproj.datadir.get_data_dir())
if not (proj/'proj.db').is_file():
    raise RuntimeError('PyProj proj.db missing')
# Rasterio wheels may bundle a different PROJ release. Prefer their own database.
from importlib.util import find_spec
rio = Path(find_spec('rasterio').origin).parent
rio_proj = rio/'proj_data'
chosen = rio_proj if (rio_proj/'proj.db').is_file() else proj
os.environ['PROJ_DATA'] = os.environ['PROJ_LIB'] = str(chosen)
if (rio/'gdal_data').is_dir():
    os.environ['GDAL_DATA'] = str(rio/'gdal_data')
from rasterio.crs import CRS
CRS.from_epsg(3035)
pyproj.CRS.from_epsg(3035)
import idna
assert hasattr(idna, 'IDNAError'), f'Unexpected idna module: {idna.__file__}'
from streamlit.web import cli
sys.argv = ['streamlit', 'run', str(root/'app.py'), *sys.argv[1:]]
cli.main()
