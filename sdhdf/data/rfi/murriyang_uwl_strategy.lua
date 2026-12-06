-- AOFlagger strategy for Murriyang (Parkes) UWL scans, used by sdhdf.flagging.flag_aoflagger.
-- The input has had the sky and bandpass removed, so what stands out is RFI.
-- The background is smoothed along frequency only: in a fast scan a source
-- crosses the beam in a few integrations and would be flagged as a time burst.

aoflagger.require_min_version("3.0")

function execute(input)
  local threshold = 1.0
  for _, polarization in ipairs(input:get_polarizations()) do
    local image = input:convert_to_polarization(polarization):convert_to_complex("amplitude")
    local original = image:copy()
    -- Flag the strongest RFI first so it does not pull up the background
    for _, scale in ipairs({ 4, 2 }) do
      aoflagger.sumthreshold(image, scale * threshold, scale * threshold, true, true)
      local channels = image:copy()
      aoflagger.threshold_channel_rms(channels, 3.0 * scale, true)
      image:join_mask(channels)
      image:set_visibilities(original)
      aoflagger.low_pass_filter(image, 1, 31, 1.0, 5.0)
      local residual = original - image
      residual:set_mask(image)
      image = residual
    end
    aoflagger.sumthreshold(image, threshold, threshold, true, true)
    if input:is_complex() then
      image = image:convert_to_complex("complex")
    end
    input:set_polarization_data(polarization, image)
  end
  aoflagger.scale_invariant_rank_operator(input, 0.2, 0.2)
end
