import unittest
import numpy as np
import torch
from channel_competition.intent.action_value import rank_actions,ActionValue,ACTION_FEATURES
from channel_competition.intent.action_training import outcome_loss


class ActionValueTests(unittest.TestCase):
    def test_action_value_can_distinguish_delay_without_overriding_permission(self):
        cost=np.array([10.,10.06,1.]);feasible=np.array([True,True,False])
        probability=np.array([.1,.95,1.]);duration=np.array([30.,3.,1.])
        self.assertEqual(rank_actions(cost,feasible,0,probability,duration,.25,False),1)
        self.assertEqual(rank_actions(cost,feasible,0,probability,duration,.25,True),0)
        cost[1]=11.
        self.assertEqual(rank_actions(cost,feasible,0,probability,duration,.25,False),0)

    def test_censored_branch_is_a_lower_bound_not_an_invented_failure(self):
        p=torch.tensor([.2],requires_grad=True);seconds=torch.tensor([10.],requires_grad=True)
        loss=outcome_loss(p,seconds,np.array(['censored']),np.array([40.]),[True]);loss.backward()
        self.assertEqual(float(p.grad),0.)
        self.assertLess(float(seconds.grad),0.)
        loss=outcome_loss(p,torch.tensor([50.]),np.array(['censored']),np.array([40.]),[True])
        self.assertEqual(float(loss.detach()),0.)

    def test_delay_is_an_action_input_independent_of_history_identity(self):
        model=ActionValue('split');x=torch.zeros(2,len(ACTION_FEATURES)+2)
        x[1,ACTION_FEATURES.index('remaining_departure')]=1.
        with torch.no_grad():
            for parameter in model.head.parameters():parameter.zero_()
            model.head[0].weight[0,ACTION_FEATURES.index('remaining_departure')]=1.
            model.head[2].weight[1,0]=1.
            probability,seconds=model.read(x)
        self.assertEqual(float(probability[0]),float(probability[1]))
        self.assertGreater(float(seconds[1]),float(seconds[0]))


if __name__=='__main__':unittest.main()
