import torch
import torch.nn as nn

class EMDLoss(nn.Module):
    def __init__(self, p=2):
        super(EMDLoss, self).__init__()
        self.p = p

    def forward(self, p_target, p_estimate):
        """
        Calculates the Earth Mover's Distance between two distributions.
        """
        # Calculate the cumulative distribution functions (CDF)
        cdf_target = torch.cumsum(p_target, dim=1)
        cdf_estimate = torch.cumsum(p_estimate, dim=1)
        
        # Calculate the p-norm of the difference between CDFs
        cdf_diff = torch.abs(cdf_target - cdf_estimate)
        emd_loss = torch.mean(torch.pow(cdf_diff, self.p))
        
        return emd_loss 