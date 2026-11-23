"""Little non-GWTC cell-average example: unequal log bins, arbitrary feature names,
non-default credibility and optional products absent. No data from a paper run."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np, h5py
from landscape_viewer.paper_data import read_plot_data

class PaperDataTest(unittest.TestCase):
    def test_cell_average_and_weighted_profiles(self):
        with TemporaryDirectory() as dd:
            p=Path(dd)/'results.h5'
            e=np.array([1.,2.,5.,11.]); m=(e[:-1]+e[1:])*.5;w=np.diff(e);dln=np.diff(np.log(e)); jac=w/dln
            mask=np.tri(3,dtype=bool);averages=np.array([[2,0,0],[3,2,0],[1,4,2]],float);averages/=np.sum(averages*np.outer(w,w))
            feature='Uncatalogued-low'
            with h5py.File(p,'w') as h:
                h.attrs.update(grid_location='cells',log_base=10.,analysis_geometry='linear',feature_measure='linear',credible_mass=.8)
                for a in ('m1','m2'):
                    h['coordinates/'+a]=m;h['coordinates/'+a+'_edges']=e;h['coordinates/quadrature_'+a]=w
                h['maps/reference_density']=averages;h['coordinates/mask']=mask
                h['posterior/weights']=[.2,.6,.2];h['posterior/marginal1_quantiles']=np.tile(averages@w,(3,1))
                h['posterior/marginal2_quantiles']=np.tile(w@averages,(3,1))
                g=h.create_group('features/'+feature);g.attrs['type']='peak'
                g['projection_m1']=np.array([[0,.2,0],[0,.3,0],[.1,0,0]]);g['present']=[True]*3;g['measurement_valid']=[True,True,False]
            d=read_plot_data(p,[],['features/'+feature])
            np.testing.assert_allclose(d['density'],averages*np.outer(jac,jac))
            assert np.isclose(np.sum(d['density']*np.outer(dln,dln)),1)
            assert .8 in d['hpd'] and .9 not in d['hpd']
            np.testing.assert_allclose(d['marginal_q']['m1'][1],(averages@w)*jac)
            np.testing.assert_allclose(d['profiles']['features/'+feature]['m1'][1],[0,.3*jac[1],0])
            assert not d['pairs']['m1'] and not d['pairs']['m2'] and d['marginals']=={'m1':[],'m2':[]}

if __name__ == '__main__':
    unittest.main()
