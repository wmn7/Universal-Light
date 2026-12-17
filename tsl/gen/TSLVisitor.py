# Generated from TSL.g4 by ANTLR 4.13.2
from antlr4 import *
if "." in __name__:
    from .TSLParser import TSLParser
else:
    from TSLParser import TSLParser

# This class defines a complete generic visitor for a parse tree produced by TSLParser.

class TSLVisitor(ParseTreeVisitor):

    # Visit a parse tree produced by TSLParser#program.
    def visitProgram(self, ctx:TSLParser.ProgramContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#scenario.
    def visitScenario(self, ctx:TSLParser.ScenarioContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#IntersectionStmt.
    def visitIntersectionStmt(self, ctx:TSLParser.IntersectionStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#SumocfgStmt.
    def visitSumocfgStmt(self, ctx:TSLParser.SumocfgStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#NetsStmt.
    def visitNetsStmt(self, ctx:TSLParser.NetsStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#RoutesStmt.
    def visitRoutesStmt(self, ctx:TSLParser.RoutesStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#StartTimeStmt.
    def visitStartTimeStmt(self, ctx:TSLParser.StartTimeStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#EdgesStmt.
    def visitEdgesStmt(self, ctx:TSLParser.EdgesStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#ConnectionStmt.
    def visitConnectionStmt(self, ctx:TSLParser.ConnectionStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#files.
    def visitFiles(self, ctx:TSLParser.FilesContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#string_list.
    def visitString_list(self, ctx:TSLParser.String_listContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#label.
    def visitLabel(self, ctx:TSLParser.LabelContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#dataset.
    def visitDataset(self, ctx:TSLParser.DatasetContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#training.
    def visitTraining(self, ctx:TSLParser.TrainingContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#UseStmt.
    def visitUseStmt(self, ctx:TSLParser.UseStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#DurationStmt.
    def visitDurationStmt(self, ctx:TSLParser.DurationStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#WorkersStmt.
    def visitWorkersStmt(self, ctx:TSLParser.WorkersStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#TimestepsStmt.
    def visitTimestepsStmt(self, ctx:TSLParser.TimestepsStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#BatchSizeStmt.
    def visitBatchSizeStmt(self, ctx:TSLParser.BatchSizeStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#RolloutStepsStmt.
    def visitRolloutStepsStmt(self, ctx:TSLParser.RolloutStepsStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#EpochsStmt.
    def visitEpochsStmt(self, ctx:TSLParser.EpochsStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#LearningRateStmt.
    def visitLearningRateStmt(self, ctx:TSLParser.LearningRateStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#ExtractorStmt.
    def visitExtractorStmt(self, ctx:TSLParser.ExtractorStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#FeaturesStmt.
    def visitFeaturesStmt(self, ctx:TSLParser.FeaturesStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#AugmentStmt.
    def visitAugmentStmt(self, ctx:TSLParser.AugmentStmtContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#lr_mode.
    def visitLr_mode(self, ctx:TSLParser.Lr_modeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#rule_decl.
    def visitRule_decl(self, ctx:TSLParser.Rule_declContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#action.
    def visitAction(self, ctx:TSLParser.ActionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#AndExpr.
    def visitAndExpr(self, ctx:TSLParser.AndExprContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#MulDiv.
    def visitMulDiv(self, ctx:TSLParser.MulDivContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#AddSub.
    def visitAddSub(self, ctx:TSLParser.AddSubContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#Parens.
    def visitParens(self, ctx:TSLParser.ParensContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#NumberLit.
    def visitNumberLit(self, ctx:TSLParser.NumberLitContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#Compare.
    def visitCompare(self, ctx:TSLParser.CompareContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#NotExpr.
    def visitNotExpr(self, ctx:TSLParser.NotExprContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#MetricRef.
    def visitMetricRef(self, ctx:TSLParser.MetricRefContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by TSLParser#OrExpr.
    def visitOrExpr(self, ctx:TSLParser.OrExprContext):
        return self.visitChildren(ctx)



del TSLParser