"""Parallel group-level staged-alignment benchmarking."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import SimpleITK as sitk
from aicspylibczi import CziFile
from .czi import inspect_czi
from .fusion import r_squared
from .refinement import image, ncc, run_rigid2d_affine2d_affine3d
from .registration import overlap_slices, phase_correlation_shift

def _worker(path: str, group: dict, spacing: tuple[float,float,float]) -> dict:
    czi=CziFile(path); results=[]
    for pair in group['pairs']:
        if not pair['has_image_overlap']:
            results.append({**pair,'status':'gap-metadata-only'}); continue
        a=np.squeeze(czi.read_image(S=pair['left_scene'])[0]).astype(np.float32); b=np.squeeze(czi.read_image(S=pair['right_scene'])[0]).astype(np.float32)
        baseline=int(round(pair['z_delta_um']/spacing[2])); sa,sb=overlap_slices(a.shape,(baseline,0,0)); fixed,moving=a[sa],b[sb]
        limits=(max(1,round(a.shape[0]*.03)),max(1,round(a.shape[1]*.05)),max(1,round(a.shape[2]*.05)))
        started=perf_counter(); fft=phase_correlation_shift(fixed,moving,(0,0,0),limits); ft=perf_counter()-started
        fi,mi=image(fixed,spacing),image(moving,spacing); tx=sitk.Euler3DTransform(); tx.SetTranslation((-fft[2]*spacing[0],-fft[1]*spacing[1],-fft[0]*spacing[2]))
        staged=run_rigid2d_affine2d_affine3d(fixed,moving,spacing,(fft[2]*spacing[0],fft[1]*spacing[1],fft[0]*spacing[2]),(limits[2]*spacing[0],limits[1]*spacing[1]),limits[0]*spacing[2])
        results.append({**pair,'status':'aligned','metadata_shift_zyx':[baseline,0,0],'fft_shift_zyx':fft,
          'fft':{'seconds':ft,'r2':r_squared(fixed,moving,fft),'ncc':ncc(fi,mi,tx)},
          'rigid2d':{'seconds':staged['rigid2d_seconds'],'r2':staged['rigid2d_r_squared'],'ncc':ncc(fi,mi,staged['rigid2d_transform'])},
          'affine2d':{'seconds':staged['affine2d_seconds'],'r2':staged['affine2d_r_squared'],'ncc':ncc(fi,mi,staged['affine2d_transform'])},
          'affine3d':{'seconds':staged['affine3d_seconds'],'r2':staged['affine3d_r_squared'],'ncc':ncc(fi,mi,staged['transform'])}})
    return {'group_id':group['group_id'],'xy_um':group['xy_um'],'scenes_low_to_high_z':group['scenes_low_to_high_z'],'pairs':results}

def align_groups_parallel(path: Path, manifest: dict, workers: int=3) -> list[dict]:
    spacing=inspect_czi(path).voxel_size_um
    if spacing is None: raise ValueError('Physical voxel spacing is required.')
    with ProcessPoolExecutor(max_workers=min(workers,len(manifest['scene_groups']))) as pool:
        return [future.result() for future in [pool.submit(_worker,str(path),group,spacing) for group in manifest['scene_groups']]]
