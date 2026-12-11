#!/usr/bin/env python3
"""Generate and verify the results of the final Book 52 chapter, version 08."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = ROOT / 'checks'
REFERENCE = ROOT / 'reference'
SOLVER = ROOT / 'estudios_caputo.py'
DEPS = ('numpy', 'scipy', 'pandas', 'matplotlib', 'scikit-image', 'gudhi', 'mpmath')


def require_dependencies():
    missing = []
    for name in DEPS:
        try:
            version(name)
        except PackageNotFoundError:
            missing.append(name)
    if missing:
        raise RuntimeError('Instale requirements.txt. Faltan: ' + ', '.join(missing))


def auxiliary(script, output, *args):
    process = subprocess.run(
        [sys.executable, str(CHECKS / f'{script}.py'), *(str(arg) for arg in args)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding='utf-8', errors='replace', check=False,
    )
    output.write_text(process.stdout, encoding='utf-8')
    if process.returncode:
        raise RuntimeError(f'Error en {script}.py ({process.returncode})\n{process.stdout[-5000:]}')


def manifest(folder):
    return [{'archivo': file.relative_to(folder).as_posix(), 'bytes': file.stat().st_size,
             'sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
            for file in sorted(folder.rglob('*')) if file.is_file()]


def run(destination: Path):
    require_dependencies()
    os.environ.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    import estudios_caputo
    from checks.cotejo import SUPPLEMENT, report
    from checks.tiempos import write_timings
    from checks.topologia import compare_topology

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'La salida ya existe. Elija otra ruta con --salida: {destination}')
    with tempfile.TemporaryDirectory(prefix='.libro52-', dir=destination.parent) as staging:
        results = Path(staging) / 'resultados'
        validation = results / SUPPLEMENT
        validation.mkdir(parents=True)
        print('Estudios 5.1–5.3', flush=True)
        estudios_caputo.main(results)
        print('Comparaciones auxiliares y sensibilidad', flush=True)
        auxiliary('temporal', validation / 'study1_comparacion_temporal.txt',
                  '--output', validation / 'study1_comparacion_temporal.csv')
        auxiliary('oscillator', validation / 'study7_oscilador.txt',
                  '--output', validation / 'study7_oscilador.csv')
        auxiliary('vector_ablation', validation / 'ejecucion_ablacion.txt',
                  SOLVER, '--output-directory', validation)
        auxiliary('finite_element_hodge', validation / 'study2_finite_element_hodge.txt',
                  SOLVER, '--output-directory', validation)
        for name, data in (
            ('tabla_impresa', REFERENCE / 'Tabla_4_impresa_para_ponderacion.csv'),
            ('sin_redondear', results / '5.3' / 'Table_4_topology_candidate_selection.csv'),
        ):
            auxiliary('study3_weight_sensitivity', validation / f'study3_ponderaciones_{name}.txt',
                      data, '--output', validation / f'study3_ponderaciones_{name}.csv')
        compare_topology(results, validation)
        write_timings(validation)
        report(results, REFERENCE / 'tablas_impresas.json')
        metadata_file = results / 'run_metadata.json'
        metadata = json.loads(metadata_file.read_text(encoding='utf-8'))
        metadata['comprobaciones'] = {name: version(name) for name in ('gudhi', 'mpmath')}
        metadata['hilos_blas'] = 1
        metadata_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        (results / 'manifest.json').write_text(
            json.dumps(manifest(results), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if destination.exists():
            raise FileExistsError(f'La ruta de salida se creó durante la ejecución: {destination}')
        results.rename(destination)
    print(f'Resultados verificados en {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--salida', type=Path, default=Path('resultados_recalculados'),
                        help='Directorio nuevo para los CSV, las figuras y las comprobaciones.')
    args = parser.parse_args()
    try:
        run(args.salida.resolve())
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
