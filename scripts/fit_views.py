"""Fit one GNM head (shared identity) to several images of the same character.

python fit_views.py <image_dir> <out.npz> [--single-image-preset] [--landmarks edge_xxs]
Saves the 729 detected landmarks per image, the fitted parameters, the fitted meshes and the fitted cameras.
"""
import os, sys, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('GNM_CACHE_DIR', os.path.join(os.path.dirname(HERE), 'cache'))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np
import jax
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy

src, out = sys.argv[1], sys.argv[2]
lm_preset = sys.argv[sys.argv.index('--landmarks') + 1] if '--landmarks' in sys.argv else 'vit_large'
V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD

t0 = time.time()
sample = sample_data_loader.load_sample(src)
print('scenario', sample.scenario, 'images', sample.images.shape, [p.name for p in sample.media_paths], flush=True)
landmark_model = landmarks.LandmarkModel.from_remote(version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset(lm_preset))
gmr_model = gmr.GMRModel.from_remote(version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE,
                                     signature='inference_with_camera_to_image')
gnm_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=HEAD)
gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
print('models loaded %.0fs' % (time.time() - t0), flush=True)

detector = iterative_detector.IterativeDetector(model=landmark_model)
builder = collection_builder.CollectionBuilder.from_scenario(sample.scenario, gnm_np=gnm_np, image_processor=sample.image_processor)
fwd = lambda parameters, collection: forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=parameters, collection=collection)
fitter = first_order_fitter.FirstOrderFitter(stages=presets.presets_for_scenario(sample.scenario), forward_fn=fwd,
                                             losses=face_losses.build_face_loss(gnm_np=gnm_np), verbose=True)
pre = pipeline_module.ProcessorPipeline(processors=(
    builder.processors[0],
    box_processor.IndependentImageBoxProcessor(detector=detector),
    landmarks_processor.DenseLandmarksProcessor(model=landmark_model),
    *builder.processors[1:],
    landmark_weights.OutOfFrameWeightsProcessor(),
    intrinsics.IntrinsicsFromImageSizeProcessor(),
    gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
    pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
))
t1 = time.time()
obs, init = pre.process(collection_module.Collection(), parameters_module.FittingParameters())
print('detect + landmarks + GMR %.0fs' % (time.time() - t1), flush=True)
t2 = time.time()
fitted = fitter.fit(obs, init).parameters
print('fit %.0fs' % (time.time() - t2), flush=True)

def run(p):
    o = fwd(p, obs)
    return o

res = {}
for tag, p in (('init', init), ('fit', fitted)):
    o = run(p)
    g = p.gnm.broadcast_to(obs.batch_shape)
    res[tag + '_vertices'] = np.asarray(o.vertices)            # P F U V 3, posed
    res[tag + '_neutral'] = np.asarray(o.neutral_vertices)      # bind pose, identity only
    res[tag + '_expr_vertices'] = np.asarray(o.just_expression_vertices)
    res[tag + '_landmarks_2d'] = np.asarray(o.landmarks_2d)
    res[tag + '_landmarks_3d'] = np.asarray(o.landmarks_3d)
    res[tag + '_identity'] = np.asarray(g.identity.value)
    res[tag + '_expression'] = np.asarray(g.expression.value)
    res[tag + '_rotations'] = np.asarray(g.rotations.value)
    res[tag + '_translation'] = np.asarray(g.translation.value)
    res[tag + '_w2c'] = np.asarray(o.camera.world_to_camera_matrix)
    res[tag + '_K'] = np.asarray(o.camera.intrinsic_matrix)
lm = obs.landmarks
print('landmark fields', [f for f in dir(lm) if not f.startswith('_')])
res['obs_points'] = np.asarray(lm.points)
for f in ('weights', 'mask', 'sigmas'):
    v = getattr(lm, f, None)
    if v is not None and not callable(v):
        try: res['obs_' + f] = np.asarray(v)
        except Exception as e: print('skip', f, e)
res['faces'] = np.asarray(gnm_np.faces if hasattr(gnm_np, 'faces') else gnm_np.triangles)
res['landmark_indices'] = np.asarray(landmark_model.decoder.metadata.landmark_indices)
res['images'] = np.array([p.name for p in sample.media_paths])
res['joint_names'] = np.array(list(gnm_np.joint_names))
np.savez_compressed(out, **res)
print('gnm attrs', [a for a in dir(gnm_np) if not a.startswith('_')])
err = np.linalg.norm(res['fit_landmarks_2d'] - res['obs_points'], axis=-1)
print('reprojection px: median %.2f mean %.2f p95 %.2f' % (np.median(err), err.mean(), np.percentile(err, 95)))
print('per image median px', np.median(err, axis=-1).reshape(-1).round(2))
print('SAVED', out, 'total %.0fs' % (time.time() - t0))
