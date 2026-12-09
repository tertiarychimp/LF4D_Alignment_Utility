"""Reproduce Test 13 from its saved Test 11 affine initializer."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json, shutil
import numpy as np
import SimpleITK as sitk
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from pylibCZIrw import czi
from aicspylibczi import CziFile
from lf4d_alignment import full_fusion as f
from lf4d_alignment.czi import inspect_czi
from lf4d_alignment.grouping import group_scenes
from lf4d_alignment.overlap_refinement import affine_plausible, compose, image, mask, resample_volume_and_support, tapered_bspline_displacement
import test_three_stack_alignment as lab


def read_pairs(source,group,spacing):
    pairs=[]
    for left,right in zip(group,group[1:]):
        dz=round((right.z_um-left.z_um)/spacing[2])
        a,b,_,_,crop_dz=f._registration_overlap_slabs(source,left.scene,right.scene,0,dz)
        pairs.append((a,b,crop_dz,spacing))
    return pairs

def load_affine(record):
    transform=sitk.AffineTransform(3)
    transform.SetFixedParameters(record['fixed_parameters'])
    transform.SetParameters(record['parameters'])
    assert affine_plausible(transform)[0]
    return transform

def main():
    parser = argparse.ArgumentParser(description="Reproduce the three-stack fold-free NCC B-spline experiment.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nvme-stage-root", required=True, type=Path)
    args = parser.parse_args()
    output, reference_dir, stage = args.output, args.reference_dir, args.nvme_stage_root
    if list(output.glob("test13_*")):
        raise FileExistsError("Test 13 already exists in the output directory")
    output.mkdir(parents=True, exist_ok=True)
    source, provenance = f.prepare_nvme_stage(args.input, stage)
    spacing=inspect_czi(source).voxel_size_um
    group,=group_scenes(source,50*spacing[0])
    assert [r.scene for r in group]==[1,2,0]
    f._configure_worker_threads(4)
    lower_data,upper_data=read_pairs(source,group,spacing)
    lower=lab.register_variant('global',*lower_data)
    upper=lab.register_variant('translation',*upper_data)
    left,right,dz,_=upper_data
    depth=min(len(left)-dz,len(right))
    fixed,moving=left[dz:dz+depth],right[:depth]
    ref=image(fixed,spacing)

    history=json.loads((reference_dir/'test11_constrained_affine_results.json').read_text())['trials']['0.9']
    affine=load_affine(history['transform'])
    matrix=np.array(affine.GetMatrix()).reshape(3,3)
    center=np.array(affine.GetCenter())
    offset=np.array(affine.GetTranslation())
    pitch=np.array(spacing)
    affine_crop=compose(affine,f._translation_from_shift((dz,0,0),spacing))
    affine_info={**upper[2],'selected_stage':'test11_scale90_affine','selected_ncc':history['registration_ncc']}
    initializer=(upper[0],affine_crop,affine_info)

    mesh=(4,4,1)
    cap=0.65
    spline=sitk.BSplineTransformInitializer(ref,list(mesh))
    fixed_params=np.array(spline.GetFixedParameters())
    nx,ny,nz=map(int,fixed_params[:3])
    grid_origin=fixed_params[3:6]
    grid_spacing=fixed_params[6:9]
    assert np.allclose(fixed_params[9:].reshape(3,3),np.eye(3))
    z,y,x=np.mgrid[:depth,:fixed.shape[1]:4,:fixed.shape[2]:4]
    xyz=np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    xy_training=lab.training_blocks(fixed.shape)
    train=xy_training[xyz[:,1],xyz[:,0]]
    coords=xyz*pitch
    initial_moving=(np.einsum('ij,kj->ik',coords-center,matrix)+center+offset)/pitch
    # Use one fixed training population whose source coordinates remain within
    # the moving array for every bounded horizontal B-spline displacement.
    margin=cap*np.abs(matrix[:,:2]).sum(axis=1)/pitch
    keep=train & np.all((initial_moving>=margin)&(initial_moving<np.array(moving.shape[::-1])-1-margin),axis=1)
    xyz,coords,initial_moving=xyz[keep],coords[keep],initial_moving[keep]
    target=fixed[xyz[:,2],xyz[:,1],xyz[:,0]].astype(float)
    target-=target.mean()
    target_norm=np.linalg.norm(target)
    assert target_norm>0 and len(target)>1000

    def axis_weights(coord):
        base=np.floor(coord).astype(int)
        u=coord-base
        weights=np.stack(((1-u)**3,3*u**3-6*u*u+4,-3*u**3+3*u*u+3*u+1,u**3),axis=1)/6
        return base[:,None]+np.arange(-1,3),weights

    gx,gy=((coords[:,:2]-grid_origin[:2])/grid_spacing[:2]).T
    ix,wx=axis_weights(gx); iy,wy=axis_weights(gy)
    assert ix.min()>=0 and ix.max()<nx and iy.min()>=0 and iy.max()<ny
    rows=np.repeat(np.arange(len(coords)),16)
    cols=(iy[:,:,None]*nx+ix[:,None,:]).ravel()
    weights=(wy[:,:,None]*wx[:,None,:]).ravel()
    basis=csr_matrix((weights,(rows,cols)),shape=(len(coords),nx*ny))
    moving64=moving.astype(float)
    corners=[(dx,dy,dz) for dx in (0,1) for dy in (0,1) for dz in (0,1)]

    def trilinear(points):
        base=np.floor(points).astype(int)
        frac=points-base
        values=np.zeros(len(points))
        grad=np.zeros_like(points)
        for dx,dy,dz in corners:
            ds=np.array([dx,dy,dz])
            ijk=base+ds
            weight=np.where(ds,frac,1-frac)
            v=moving64[ijk[:,2],ijk[:,1],ijk[:,0]]
            values+=v*weight.prod(axis=1)
            for axis in range(3):
                a,b=[i for i in range(3) if i!=axis]
                grad[:,axis]+=v*weight[:,a]*weight[:,b]*(1 if ds[axis] else -1)
        return values,grad

    def objective(flat):
        coefficients=flat.reshape(nx*ny,2)
        shift=basis@coefficients
        points=initial_moving+(shift@matrix[:,:2].T)/pitch
        samples,grad=trilinear(points)
        samples-=samples.mean()
        norm=np.linalg.norm(samples)
        ncc=float(np.dot(samples,target)/(norm*target_norm))
        sensitivity=target/(norm*target_norm)-ncc*samples/(norm*norm)
        positional=(grad/pitch)@matrix[:,:2]
        return -ncc, -(basis.T@(positional*sensitivity[:,None])).ravel()

    zero=np.zeros(nx*ny*2)
    value0,_=objective(zero)
    # Check analytic derivatives against finite differences before fitting.
    probe=np.linspace(-.05,.05,len(zero))
    _,gradient=objective(probe)
    for i in (9,31,65,88):
        delta=np.zeros_like(probe); delta[i]=1e-5
        estimate=(objective(probe+delta)[0]-objective(probe-delta)[0])/(2e-5)
        np.testing.assert_allclose(estimate,gradient[i],atol=3e-5)
    result=minimize(objective,zero,jac=True,method='L-BFGS-B',
                    bounds=[(-cap,cap)]*len(zero),options=dict(maxiter=100,ftol=1e-10,gtol=1e-7))
    assert result.fun<=value0 and np.max(np.abs(result.x))<=cap+1e-10
    coef=result.x.reshape(ny,nx,2)
    params=np.concatenate([np.tile(coef[:,:,axis],(nz,1,1)).ravel() for axis in (0,1)]+[np.zeros(nx*ny*nz)])
    spline.SetParameters(tuple(params))
    for i in np.linspace(0,len(coords)-1,21,dtype=int):
        analytic=np.r_[basis[i]@result.x.reshape(nx*ny,2),].ravel()
        np.testing.assert_allclose(np.array(spline.TransformPoint(tuple(coords[i])))-coords[i],
                                   np.r_[analytic,0.],atol=1e-8)
    # Cubic B-spline XY derivatives are convex combinations of adjacent
    # coefficient differences. Z is unchanged and the taper only scales XY,
    # so the XY gradient norm bound below also rules out folds after tapering.
    dx=np.max(np.abs(np.diff(coef,axis=1)),axis=(0,1))/grid_spacing[0]
    dy=np.max(np.abs(np.diff(coef,axis=0)),axis=(0,1))/grid_spacing[1]
    gradient_bound=float(np.linalg.norm(np.column_stack((dx,dy))))
    assert gradient_bound<1 and np.linalg.det(matrix)>0
    tapered=tapered_bspline_displacement(spline,left,spacing,(dz,0,0),depth,1)
    crop_field=f._slab_displacement(spline,ref)
    applied_field=f._slab_displacement(tapered,image(left,spacing))
    residual=sitk.GetArrayViewFromImage(crop_field)
    magnitude=np.linalg.norm(residual,axis=-1)
    minimum_jac=float(sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(applied_field)).min())
    assert minimum_jac>0
    candidate_crop=compose(affine,spline)
    initial_pixels,initial_support=resample_volume_and_support(moving,ref,spacing,affine)
    fitted_pixels,fitted_support=resample_volume_and_support(moving,ref,spacing,candidate_crop)
    crop_common=initial_support&fitted_support
    before,after,n=f._compare_on_shared_support(fixed,(initial_pixels,initial_support),(fitted_pixels,fitted_support))
    crop_held=crop_common&~xy_training
    crop=dict(shared_ncc_initializer=before,shared_ncc_fitted=after,support_voxels=n,
              held_out_initializer=f._ncc(fixed[crop_held],initial_pixels[crop_held]),
              held_out_fitted=f._ncc(fixed[crop_held],fitted_pixels[crop_held]))
    print('Training NCC',-value0,-result.fun,'crop',crop,'min Jacobian',minimum_jac,flush=True)
    fitted_info={**affine_info,'selected_stage':'diagnostic_bounded_ncc_bspline','selected_ncc':after}
    refined=(initializer[0],compose(affine_crop,tapered),fitted_info)

    slabs={}
    worker_original=f._fuse_one_column_slabbed
    def render(scratch,key,solution):
        solutions=iter((lower,solution))
        slabs[key]={}
        def worker(*args,**kwargs):
            observer=kwargs['review_slab']
            def observe(start,reference,scenes):
                if 1 in scenes and 2 in scenes:
                    a,sa,tx,begin,end=scenes[1]
                    b,sb,*_=scenes[2]
                    valid=sa&sb
                    if valid.any():
                        shape=(end-begin,512,512)
                        region=mask(np.broadcast_to(~lab.training_blocks(shape),shape),spacing)
                        region.SetOrigin((0.,0.,begin*spacing[2]))
                        held=sitk.GetArrayFromImage(sitk.Resample(
                            region,reference,tx,sitk.sitkNearestNeighbor,0,
                        )).astype(bool)
                        slabs[key][start]=(a,b,valid,held)
                observer(start,reference,scenes)
            kwargs['review_slab']=observe
            return worker_original(*args,**kwargs)
        with patch.object(lab,'register_variant',lambda *args:next(solutions)),patch.object(f,'_fuse_one_column_slabbed',worker):
            return lab.run_variant(source,scratch,stage,key,'global')

    with TemporaryDirectory(dir=stage,prefix='test13-fold-free-',ignore_cleanup_errors=True) as work:
        scratch=Path(work)
        base=render(scratch,'affine_initializer',initializer)
        assert abs(base['seams'][1]['ncc']-history['final']['ncc'])<1e-8
        trial=render(scratch,'test13_fold_free_ncc_bspline',refined)
        assert trial['fused_shape_zyx']==base['fused_shape_zyx']
        names=['affine_initializer','test13_fold_free_ncc_bspline']
        shared={k:lab.Moments() for k in names}
        held={k:lab.Moments() for k in names}
        for start in sorted(set.intersection(*(set(v) for v in slabs.values()))):
            a,b=(slabs[key][start] for key in names)
            both=a[2]&b[2]
            assert np.array_equal(a[3],b[3])
            held_both=both&a[3]
            for key,(left_im,right_im,_,_) in zip(names,(a,b)):
                shared[key].add(left_im[both],right_im[both])
                held[key].add(left_im[held_both],right_im[held_both])
        scores={}
        n_init=base['seams'][1]['valid_voxels']
        for key,r in zip(names,(base,trial)):
            s=r['seams'][1]
            scores[key]=dict(final_preblend_ncc=s['ncc'],valid_overlap_voxels=s['valid_voxels'],
                             overlap_relative_to_affine=s['valid_voxels']/n_init,held_out=s['held_out'],
                             shared_preblend=shared[key].report(),shared_held_out=held[key].report())
        details=dict(test='test13',zen_pair=[3,1],source_staging=provenance,grid_zyx=trial['fused_shape_zyx'],
                     affine_initializer='test11_constrained_affine_results.json, 0.90 minimum scale',
                     mesh_xyz=mesh,bound_um_per_xy_coefficient=cap,z_displacement_um=0.,
                     fixed_training_samples=len(coords),sampled_training_ncc_before=-value0,
                     sampled_training_ncc_fitted=-float(result.fun),optimizer=dict(
                        converged=bool(result.success),iterations=int(result.nit),message=str(result.message)),
                     displacement_um=dict(median=float(np.median(magnitude)),p95=float(np.quantile(magnitude,.95)),max=float(np.max(magnitude))),
                     xy_gradient_operator_norm_upper_bound=gradient_bound,min_tapered_residual_jacobian=minimum_jac,
                     affine_determinant=float(np.linalg.det(matrix)),crop_comparison=crop,
                     scores=scores,transform=f._transform_record(spline))
        p=scratch/'test13_fold_free_ncc_bspline_unfused_review.czi'
        assert [x.findtext('Color') for x in CziFile(str(p)).meta.findall('.//DisplaySetting/Channels/Channel')]==['#FFFF0000','#FF00FF00','#FFFF0000']
        with czi.open_czi(str(p)) as rendered,czi.open_czi(str(reference_dir/'test11_scale90_unfused_review.czi')) as ref_file:
            assert rendered.total_bounding_box==ref_file.total_bounding_box
            for zi in (0,113,222,trial['fused_shape_zyx'][0]-1):
                for ch in (0,1):
                    np.testing.assert_array_equal(rendered.read(plane={'Z':zi,'C':ch}),ref_file.read(plane={'Z':zi,'C':ch}))
        contents=json.dumps(details,indent=2,allow_nan=False)
        with p.open('rb') as src,(output/p.name).open('xb') as dst:
            shutil.copyfileobj(src,dst)
        with (output/'test13_fold_free_ncc_bspline_results.json').open('x',encoding='utf-8') as handle:
            handle.write(contents+'\n')
        print(json.dumps({k:v for k,v in details.items() if k not in ('transform','source_staging')},indent=2))




if __name__ == '__main__':
    main()
