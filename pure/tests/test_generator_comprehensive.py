=2)in(verbosityst.ma
    unitteutput detailed on tests with# Ru
       2)
 andom.seed(4
    np.ral_seed(42)rch.manutotests
    ducible  reprod fort random see# Se:
    ain__'= '__mf __name__ =ct)


in_info, diioattentstance(IsInf.assert      selall())
  e(output).sfinittorch.irue(rtTself.asse      dim))
  es, feature_al_nodum_spati (nput.shape,ual(outelf.assertEq      st
  puCheck out# 
              )
          vecs
    eigenenvals, , eigedge_indexres, ral_featuures, spectl_feat spatia            on(
   ti atten =on_infoput, attenti       out
     h.no_grad():   with torc    
     
    elf.device)s).to(sde_noectral, num_spnodesl_patian(num_srch.randtoigenvecs =        e)
 evices).to(self.dtral_nodend(num_spech.rals = torcenvaeig     evice)
   to(self.d)). 2des *_spatial_no(2, num_nodes,  num_spatialnt(0,orch.randi = tndexdge_i    eice)
    elf.dev(s).toput_dimectral_ins, spal_noden(num_spectrh.rand torctures =ctral_fea    spee)
    elf.devic).to(s_dim, featurenodespatial_.randn(num_s torcheatures =spatial_f       atures
 st feeate te # Cr
           
    device) ).to(self.     nput_dim
  pectral_i_dim=sal_inputctr spe         ,
  ads=8      num_hem,
      ature_diim=feture_d fea        
   nLayer(ridAttentio Hybntion =      atten layer
  te attentio    # Crea       
  
   = 2im _input_dtral  spec     64
  ture_dim =ea   f
      100ral_nodes =  num_spect      0
40odes = atial_n_sp  num  
    ches.""" branism with mechantionon of attenratinteg""Test i       "on(self):
 n_integratist_attentiof te   de         
 o)
   ral_inf, spectspectral'anced_enhertIn(' self.ass           )
imidden_d), ht.size(-1ral_outpuctal(spelf.assertEqu   se     n_dim)
    e(-1), hidde.sizoutputal(spatial_rtEqulf.asse       se  on
   entittor atible fmpaputs are co # Check out
               
        )r_edge_index_features, l(lral= spectrectral_info sp_output,    spectral    
     ral branchspect Test        # 
                      )
 
     os_p hr_pos, lrpping,_hr_ma    lr_to        
    ,r_edge_indexge_index, hedes, lr_ lr_featur          ial(
     spatoutput =  spatial_          h
 ancl brest spatia # T          _grad():
 rch.no    with to         
 .device)
  self.to(nodes, 3)num_ch.randn(_pos = tor lr    device)
   o(self.s * 4, 3).tnum_noderandn( torch.os =      hr_pice)
  (self.dev 4, 4)).toes * (num_nod num_nodes,ndint(0, = torch.ramappinghr_   lr_to_  
   lf.device)se.to(odes * 8)) num_nes * 4, (2,num_nod, randint(0dex = torch._edge_in
        hr.device)(selfs * 2)).to2, num_nodenum_nodes, (randint(0, h.index = torc    lr_edge_
    lf.device)).to(sechannelsinput_, n(num_nodesrch.randtoeatures = lr_f        puts
ate test in  # Cre           
 vice)
  .de.to(self
        )cy_bands=4frequen        num_    64,
nvectors=m_eigenu       dim,
     hidden_en_dim=        hidd
    dden_dim,nels=hiutput_chan           onels,
 put_channnels=in  input_cha         onBranch(
 constructi SpectralRetral =      spech
  ancal brpectrCreate s #    
       ce)
     (self.devito       ).ks=1
 oc_residual_blum   n    1,
     rs=psample_laye    num_u       n_dim,
 iddehannels=hidden_c         h
   idden_dim,channels=htput_        ou
    ls,t_channennels=inpuhat_c    inpu      e(
  onialBackbpatal = Sspati
        backboneate spatial      # Cre
         dim = 64
   hidden_   2
    annels = t_ch        inpu = 100
  num_nodes    """
   branches.ctralspel and n spatiaty betweelibiompatist c"""Te
        (self):ibilityctral_compat_spatial_spe  def test
     
     else 'cpu')() s_availableh.cuda.ia' if torc.device('cudtorchevice =    self.d    ):
 (self def setUp"
    
   ""ents.ent componn differetweegration bt inte  """TestCase):
  test.Testion(unitrantIntegness TestCompo")


clautput ofirstffers from  ditput {i}    f"Ou                     l=1e-6),
  i], atos[0], outputs[utputlclose(och.al(torTrue.assert  self         ts)):
 utpulen(oin range(1,  i 
        forode) in eval mdenticalbe icy (should enconsistk # Chec             
  t)
 append(outpu outputs.            
              )_pos
     _pos, lring, hrr_mappo_h       lr_t         index,
    r_edge_ge_index, h_edes, lreatur     lr_f             (
  tornera _ = ge    output,    
        .no_grad():  with torch
          range(3):for _ in     
    puts = []  outsses
      d paartiple forw       # Mul
 
        e)evico(self.dnodes, 3).tum_lr_dn(self.ntorch.ran lr_pos = e)
       o(self.devic).t_hr_nodes, 3.numlfsendn(h.ra = torcpos        hr_ice)
.to(self.deves, 4))um_hr_nodf.ns, (selm_lr_nodeself.nurandint(0,  torch.pping = lr_to_hr_ma  ce)
     f.devio(sel)).ts * 2odehr_n, self.num_es, (2odr_n self.num_hint(0,ndrch.ra toe_index =     hr_edgdevice)
   o(self.2)).tlr_nodes *  self.num__nodes, (2,lf.num_lrt(0, sendinrch.rae_index = to lr_edgce)
       o(self.devinels).tut_chanlf.inplr_nodes, seself.num_ndn(s = torch.ra lr_feature     inputs
   te test # Crea            

   c behaviortierminis for detodeon mo evaluati t  # Setal()or.evgenerat 
             vice)
  to(self.de
        ).s=4headm_attention_     nu
       2,rs=3envecto_eigum   n  1,
       dual_blocks=m_resinu          1,
  rs=layesample__up       numm,
     f.hidden_di_dim=selidden           hchannels,
 lf.output_els=set_chann    outpu      annels,
  elf.input_chchannels=sput_        in   ator(
 ybridGener= Hator       gener."""
  passes forward  repeatedrossaconsistency ""Test c"
        (self):ward_passespeated_for_retest
    def            )
     t).all()utpusfinite(oue(torch.isertTr  self.as           
   ls))utput_channesize, self.ohr_put.shape, ((outsertEqualf.as         sel      niteness
 ns and finsiot dimeoutpu Check          #         
             )
               pos
      r_g, hr_pos, lhr_mappinlr_to_                      dex,
  _edge_inindex, hredge_res, lr_    lr_featu                    tor(
generat, _ =     outpu                
no_grad():th torch. wi              
                e)
 (self.devicize, 3).toh.randn(lr_s_pos = torclr               ce)
 (self.devize, 3).to.randn(hr_si_pos = torch          hr  ce)
    self.deviize, 4)).to( (hr_sr_size,t(0, l.randinrch = to_mappinghro_        lr_te)
        vicelf.deo(ssize * 2)).t (2, hr_0, hr_size,.randint(torchx = e_inde hr_edg               lf.device)
se * 2)).to(_size(2, lrr_size,  lh.randint(0,ndex = torcdge_i lr_e          
     elf.device)o(s_channels).tinputsize, self.r_(ltorch.randnes =    lr_featur        s
     te inputrea# C               :
 size) hr_size=hr_e,ize=lr_sizt(lr_s self.subTesth wi         sizes:
  ze in test_si_size, hr_    for lr
    
        
        ])  # Large   (100, 400       Medium
    200),  #  (50,
          Small80),   #      (20,  [
       est_sizes =  t      
        
lf.device)o(se    ).t4
    eads=_hntionte    num_at        
aphs small gr Smaller forrs=16,  #ctonum_eigenve        ,
    ual_blocks=1idm_resnu           s=1,
 le_layerum_upsamp         nn_dim,
   m=self.hiddeden_di       hid   
  ,_channelsputself.outs=el_chann      output  nnels,
    .input_chaels=selfnninput_cha       tor(
     bridGenera= Hyerator       gen"
  ""aph sizes.nt gr differek withst networ"Te   ""f):
     (selraph_sizesferent_gtest_dif  def 
                  me}")
    or {case_naros fll ze is af"Output                              
      tput)),(ouzeros_like torch.(output,rch.allclosetortFalse(f.asse   sel           :
      lues"zero vaname != "    if case_           case)
  input pt for zero zeros (exces not all output ieck       # Ch      
                }")
   r {case_nameN or Inf fo contains Na   f"Output                           
 l(),e(output).alnit(torch.isfirtTrueseelf.as        s
        ut is finiteCheck outp        #  
                   
         )           
    _poshr_pos, lrhr_mapping,      lr_to_              x,
     dehr_edge_inndex, dge_ir_eures, l lr_feat                (
        generatorutput, _ =    o              rad():
  no_gch.or  with t            me):
  case_na(case=estelf.subT    with ss:
        test_casein res atufeame, lr_e_ncas  for       
    
      ]      zero)
lr_features_alues", "zero v    (),
        s_large_feature", lrrge values  ("la     ll),
     atures_sma", lr_fealues v("small          = [
  t_cases es
        t  ice)
      f.dev, 3).to(selnodesnum_lr_elf.ndn(sh.rarctoos = lr_p
        elf.device).to(sodes, 3)num_hr_nself.ch.randn(pos = tor     hr_ce)
   viself.de)).to(_hr_nodes, 4, (self.numm_lr_nodes self.nut(0,ndin = torch.rar_mapping lr_to_h     e)
  icto(self.deves * 2)).nodr_elf.num_hodes, (2, snum_hr_n(0, self.ndinth.ra torc =index hr_edge_)
       celf.devito(se 2))._lr_nodes * self.numodes, (2,.num_lr_nelf0, sint(ndrch.rax = to_edge_inde  lrputs
      n in Commo     #    
       lf.device)
seto(nels).nput_chan, self.i_lr_nodesos(self.numch.zer= torures_zero lr_feat        values
 ith zeroest w   # T     
       * 1e3
 ) f.deviceo(sells).tchannet_npuodes, self.ilr_nn(self.num_ch.randlarge = tortures_     lr_feaues
   rge valy la vertht wi     # Tes       
    * 1e-6
 device)f..to(selels)input_channf._nodes, selum_lrndn(self.nch.ra= tors_small   lr_feature  ues
    mall valvery st with     # Tes
    
        f.device)).to(sel     eads=4
   tion_hnum_atten     32,
       igenvectors=  num_e      ,
    blocks=1_residual_     num     rs=1,
  ple_layesamnum_up            en_dim,
f.hiddm=sel   hidden_di     els,
    put_channself.out_channels=  output         channels,
 elf.input_hannels=s input_c        (
   rator= HybridGeneor generat     "
   lues.""e input vaxtrem with eiortwork behav ne""Test"    
    lues(self):eme_input_vast_extr
    def te        _dim = 32
idden.helf2
        ss = nnel_cha.output  self
      els = 2t_chann  self.inpu      odes = 200
_num_hr      self.n   = 50
desr_nof.num_l   sel    'cpu')
  lsevailable() eda.is_acu torch.'cuda' ifh.device(ce = torcelf.devi:
        slf)f setUp(sede
    
    """networks.y of the tabilital sst numeric    """TeTestCase):
ty(unittest.Stabiliicalmerclass TestNu

s")
ite gradientin} has non-fter {name} paramet {if"Componen                          ,
         .grad).all()aramite(psfinorch.i(tuef.assertTr        sel      
      t")dienhas no gra{name} arameter nent {i} p"Compo     f                                  ram.grad, 
otNone(palf.assertIsN     se    
           ad:es_graram.requir    if p        ):
    arameters(.named_pomponent, param in c    for name   ts):
     nenompote(cenumerat in mponen, coor i       f   
 
             ]n
t_projectioerator.outpu     gen       attention,
.hybrid_generator      nch,
      pectral_braenerator.s  g       
   ackbone,tial_b.spanerator         ges = [
   ponent       comomponents
  for key c gradients parameter # Check
       )
        f" or Inntain NaNnts coie"Input grad                 
      rad).all(), res.gite(lr_featu.isfinrtTrue(torchasse    self.    )
"ts are None gradienput"Inrad, tures.g_fealrNotNone(elf.assertIs s      s
 put gradientinck     # Che   
        kward()
 .bac    lossm()
    t.su = outpu      loss  d pass
# Backwar         
   
    
        ), lr_pos hr_posr_mapping,_to_h  lr     ex,
     hr_edge_indindex, lr_edge_atures,  lr_fe        (
   tor, _ = generautoutp      rd pass
  wa     # For
          
 )evicelf.dseto(3).es, _lr_nodself.numorch.randn(  lr_pos = te)
      self.devices, 3).to(_hr_nodf.numselandn(s = torch.r     hr_po
   e)self.devic 4)).to(s,hr_node.num_, (selfodesum_lr_nt(0, self.ninrch.randing = to_to_hr_mapp
        lrf.device)o(sels * 2)).tm_hr_nodenu(2, self., m_hr_nodes, self.nunt(0orch.randi tdge_index =hr_e     ce)
   elf.devi)).to(snodes * 2.num_lr_s, (2, selfm_lr_nodeelf.nut(0, sinandorch.r_index = t_edge
        lrelf.device).to(srad=True)_gquires        re                
         ut_channels,elf.inplr_nodes, self.num_ch.randn(satures = tor lr_fe
       gtrackinth gradient inputs wite test       # Crea     
  ce)
   to(self.devi     ).ads=4
   _heum_attention        n,
    tors=32genvecnum_ei          ks=1,
  al_blocm_residu nu          1,
 e_layers=m_upsampl      num,
      hidden_dien_dim=self.       hidd    
 _channels,=self.outputhannelsut_c       outp     s,
nnelhaput_cf.ins=selhannelt_c  inpu          rator(
bridGene= Hynerator  ge
       ."""rator HybridGeneompletegh cw througradient flo"""Test     self):
    radients(erator_grid_gent_hybtes   def    
 )
     Inf"N or tain Nants con gradie"Input                
       rad).all(), e(x.grch.isfinittTrue(to.asser self")
        are Noneradients"Input gd, (x.grartIsNotNonef.asse     selents
   radi # Check g   
       d()
     kwarbac loss.()
       .sum output    loss =pass
    d    # Backwar    
     dex)
    h(x, edge_int, _ = brancpu     outd pass
   war    # For      
    device)
  (self.* 2)).to_nodes .num_lr, (2, selfnodeslf.num_lr_t(0, serandintorch.ex = ge_inded       ce)
 evielf.dto(sTrue).uires_grad=req             
          channels, ut_elf.inp s_lr_nodes,dn(self.numrantorch.x =     king
    adient tracgrth nputs wite test i Crea     #   
   )
     lf.device).to(se       s=4
 ency_bandum_frequ         nrs=32,
   nvectom_eige         nun_dim,
   ddeself.him=n_didde    hi       im,
 den_dhidannels=self.   output_ch         annels,
chelf.input_hannels=sut_c    inp   nch(
     tructionBraectralReconsanch = Sp      br"
  "onBranch."tructieconsSpectralRh ow throug gradient fl"Test"":
        s(self)radiental_branch_gspectrest_  def t  
        )
        adients"e grnit has non-fie}namParameter {"      f                   ,
      rad).all()aram.gfinite(ptorch.isTrue(assert    self.        ent")
     gradie} has noter {namParamead, f".grNone(paramssertIsNot   self.a             ad:
equires_graram.rf p           i():
 ersd_parametmekbone.naaram in bacname, p   for     s
 ter gradientamepar Check  
        #    nf")
    In NaN ors contaiientgrad  "Input                 
      ad).all(),_features.grlrch.isfinite(orssertTrue(t.aelf        sNone")
e ts arradien"Input gures.grad, (lr_feattIsNotNone self.asser
        finited areexist anients rad # Check g  
           rd()
   loss.backwa
       .sum()tput= ou    loss pass
    # Backward   
              s, lr_pos)
ng, hr_por_mappi lr_to_h                 x,
       r_edge_index, hedge_indelr_res, atubone(lr_fe= back  output      
 rd pass   # Forwa       

      device)o(self., 3).t_lr_nodesndn(self.num.ra torchs =    lr_po    device)
 3).to(self.odes,m_hr_ndn(self.nurch.ran = to hr_pos   ce)
    devi).to(self.des, 4)_noself.num_hrs, (_lr_nodenumself..randint(0, g = torch_mappinto_hr
        lr_ce)elf.devi2)).to(ses * hr_nodlf.num_seodes, (2, m_hr_nt(0, self.nuandinex = torch.redge_indr_      hvice)
  self.de2)).to( * m_lr_nodeslf.nuodes, (2, senum_lr_nnt(0, self.ndi.rarch = toedge_index       lr_vice)
 f.de(seld=True).toquires_gra        re                        s, 
nelt_chanself.inpum_lr_nodes, dn(self.nu= torch.raneatures      lr_fing
   ent trackradiith gnputs wte test iea     # Cr    
   vice)
    f.de  ).to(sel
      blocks=1um_residual_        ners=1,
    upsample_lay     num_,
       idden_dimnels=self.hn_chan hidde      _dim,
     iddenself.ht_channels=     outpu     s,
  _channelf.inputls=selput_channe   in     ne(
    kbo= SpatialBacne backbo      "
  ""ckbone.lBaSpatiathrough adient flow st gr""Te"       
 ents(self):ckbone_gradibaal_ati_sp  def test        
  2
dim = 3idden_ self.h     
   = 2ls_channeputout  self. 2
      channels =nput_lf.i      se
  odes = 200elf.num_hr_n s       50
 es =_nodm_lrf.nu     sel  
 lse 'cpu')ilable() e.cuda.is_avachda' if tor('cuch.deviceor.device = t        self):
 setUp(self  
    def""
  ess." correctnpropagationradient "Test g""    
tCase):t.Tesn(unittesPropagatioGradient
class Test{key}")

ey: te kermediang intssi, f"Miediatey, intermassertIn(ke      self.
      red_keys:requiin    for key 
     ']featuress', 'fused_turefeaectral_tures', 'spfeaspatial_ ['_keys =required      diate)
  (intermertIsNotNone  self.asse   results
   ediate rm Check inte #        
     ape}")
  t.shutpuape}, got {oted_sh {expec"Expected      f                 ed_shape,
 ct expeshape,ut.rtEqual(outpse     self.as
   _channels)lf.outputnodes, seum_hr_ = (self.ned_shape      expections
  t dimens outpu     # Check 
   
              )True
     rmediate= return_inte            ,
   _pos hr_pos, lrg,pinmaplr_to_hr_              index,
  dge_hr_eedge_index, tures, lr_    lr_fea       tor(
     ate = generamedi, interut   outp         
d():no_grah.rc with to   
            
device) 3).to(self.es,f.num_lr_nodandn(seltorch.r  lr_pos =       device)
 3).to(self.r_nodes,m_handn(self.nuh.rorchr_pos = t    
    e)evic.d4)).to(self, _hr_nodesself.numes, (lr_nod self.num_int(0,.randrchpping = toto_hr_ma lr_       )
lf.device)).to(ser_nodes * 2self.num_hs, (2, .num_hr_nodelf0, sedint(= torch.rane_index dg     hr_ece)
   self.devito( * 2)).esr_nodf.num_lel, ss, (2um_lr_node self.nt(0,.randinndex = torch  lr_edge_i    ice)
  .devo(selfnnels).thanput_codes, self.im_lr_nandn(self.nutorch.rres = atu  lr_fe      inputs
 e test   # Creat   
     ce)
     to(self.devi
        ).s=8_headm_attentionnu          
  64,ctors=num_eigenve    ,
        blocks=1idual_m_res   nu  2,
       le_layers=um_upsamp    n,
        .hidden_dim_dim=selfden         hid  annels,
 _chelf.outputels=s_channput    out   ls,
     _channef.inputls=selt_channe       inpu     
idGenerator(ator = Hybrer
        gen"""s.ont dimensioutpurator enete HybridGcompleest    """Tlf):
     sions(sedimenenerator_brid_ghy test_ef
    d    ct)
    info, dition_ene(attstanctIsIn self.asser  
     ention infok att     # Chec
         ape}")
  {output.she}, got d_shap {expecte"Expectedf                      hape,
  ted_s, expecpe(output.sha.assertEqual        selfidden_dim)
des, self.hf.num_hr_noe = (selshaped_expect
        mensionsut di# Check outp       
        
  )          nvecs
 igeals, eigenv, endexres, edge_iatutral_feres, specl_featu spatia         (
      onttenti = antion_infotte a    output,):
        no_grad(th torch.      wi
          .device)
elf 64).to(sum_hr_nodes,andn(self.n = torch.r   eigenvecsice)
     (self.dev.rand(64).to torcheigenvals =   
     device)lf.to(se)._nodes * 2)self.num_hr_nodes, (2, elf.num_hrint(0, storch.rand =  edge_index    
   lf.device)).to(seannelsnput_ch.i(64, self torch.randnatures =ctral_fe   spe  vice)
   ).to(self.den_dimdeids, self.hhr_nodef.num_ch.randn(selures = toratial_feat
        spest inputs # Create t    
        vice)
   ).to(self.de        annels
t_chself.inpuim=_dtral_input       spec=8,
       num_heads         dden_dim,
 m=self.hi_di   feature        ionLayer(
 Attentybridn = Httentio        a""
ions."dimensut r outpLayeAttention Hybrid"""Test
        s(self):on_dimension_attenti test_hybridef   
    d)
     eigenvecs)num__lr_nodes, f.nume, (selhaps'].secnvo['eige_infctralspeassertEqual(f.
        sel,))genvecs_eie, (num'].shapeigenvalsral_info['qual(spectertE    self.ass
    des, 64)lr_noself.num_nvecs = min(m_eige
        nuensionsl info dimspectraheck      # C 
      
    key}"): {ssing keyinfo, f"Mi, spectral_assertIn(key     self.ys:
       keuired_ reqor key in f
       al']_spectrceds', 'enhantral_featurespecigenvecs', 'envals', 'eig ['es =uired_key     reqents
   ontinfo cpectral_# Check s     
    
       }")shapeut. {outphape}, gotexpected_sted {pec      f"Ex          
        _shape,e, expectedtput.shapertEqual(ou.ass   self   
  m)den_di self.hides,num_lr_nodape = (self.ected_sh    exp   imensions
  output dheck # C
             
  )dge_indexanch(x, einfo = brtral_output, spec           
 .no_grad():with torch 
               
self.device)).to( 2)m_lr_nodes *(2, self.nur_nodes, .num_lt(0, selfdinorch.range_index = t  ed
      elf.device)nnels).to(sinput_chaodes, self.f.num_lr_nseltorch.randn(   x = nputs
      test i   # Create    
     
    ce)lf.devi    ).to(se
    s=4andquency_bm_fre      nu   s, 64),
   m_lr_nodelf.nuses=min(eigenvector  num_        
  ,dimden_lf.hidden_dim=se      hid   n_dim,
   lf.hiddels=seut_channetp ou   
        annels,f.input_ch=sellsput_channe          inch(
  ructionBraneconst = SpectralR   branch"""
     imensions.put dnch outctionBranstruSpectralReco """Test ):
       lfsions(seanch_dimenpectral_brdef test_s
    )
        or Inf"tains NaN output conkbone lBac    "Spatia               
    ll(),te(output).atorch.isfinirue(.assertT   self
     t is finiteck outpu     # Che  
        
 }")ut.shape, got {outppe}ected_shaxpcted {e"Expe         f            shape,
   ected_, exptput.shapeEqual(ou self.assertim)
       _dlf.hiddens, sehr_nodenum_lf._shape = (se expected       ions
nsut dimeoutpk ec   # Ch         
os)
    _p hr_pos, lrping,o_hr_map   lr_t                       x,
  ge_inde hr_edndex, lr_edge_iures,feat(lr_boneput = back     out   d():
    h.no_grah torc     wit  
   ice)
      lf.dev.to(se, 3)_lr_nodesdn(self.num= torch.ran_pos     lre)
    o(self.devices, 3).tr_nodlf.num_h(se torch.randn hr_pos =   evice)
    (self.d.toes, 4))nodf.num_hr_des, (sel_lr_no0, self.num.randint(orch tmapping =r_o_h       lr_tvice)
 o(self.des * 2)).t_hr_node.num (2, selfm_hr_nodes,t(0, self.nuorch.randin= t_index  hr_edge       lf.device)
.to(se * 2))_lr_nodes2, self.numr_nodes, ( self.num_l(0,rch.randint = tondex  lr_edge_i      f.device)
to(sel).elshannput_c, self.inodes_lr_n(self.numdn= torch.ran_features      lrs
   e test input # Creat   
       ce)
     .devi  ).to(selfks=1
      ocsidual_bl      num_re=2,
      le_layersm_upsamp  nu      
    dim,.hidden_hannels=selfen_c   hidd,
         dim.hidden_els=selft_channutpu       o     _channels,
utelf.inp_channels=s     input      e(
 alBackbonpatione = Sckb    ba"
    s.""t dimension outpulBackboneSpatia """Test       (self):
 imensionsl_backbone_datiasp def test_     
      im = 64
den_d    self.hid
    els = 2ann_chut self.outp 2
       _channels =lf.inputse      
   = 400odesum_hr_n     self.n = 100
   es_nodum_lrelf.n    s)
    ) else 'cpu'le(is_availabrch.cuda. toa' ifvice('cudtorch.dece =   self.devi   :
   Up(self) def set      
 """
ions.tput dimenscorrect ouroduce ents pt all compon""Test tha  "  estCase):
ttest.T(unisionstOutputDimenss Teslarator


cHybridGene Lightweighterator,t HybridGenr impord_generato.hybrimodelsfrom lAttention
atiantion, SptralAtte Specer,ntionLayte HybridAttion importrid_attenodels.hybrm
from merTransfo GraphFourih,onBrancctiralReconstruSpecttor import al_generactrm models.spefroEUpsample
GraphSAGne, alBackbopatimport Srator i_genels.spatialde

from mo / "src"))nt.parent.pare__file__)tr(Path(.insert(0, sth
sys.pac to path
# Add srh
Patib import athls
from port syy as np
impimport numpas nn
ch.nn port torrch
imto
import rt unittestpo
"""
iml stability.and numericaropagation, ient padions, grimenstput ds ou.
Testnentscompowork  netgeneratortests for sive unit ehenCompr""
hon3
"/env pyt#!/usr/bin