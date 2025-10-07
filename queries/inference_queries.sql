-- name: alerts_data
SELECT html_file_key,
       alert_internal_id,
       entity_type_id,
       alert_date,
       alert_type_id,
       status_id,
       deleted,
       p11,
       p12,
       p13,
       p14,
       p15,
       p16,
       p17,
       p18,
       p19,
       p20,
       p21,
       p22,
       p23,
       p24,
       p25,
       p26,
       p27,
       p28,
       p29,
       p30,
       p31,
       p32,
       p33,
       p34,
       p35,
       p36,
       p37,
       p38,
       p39,
       p40,
       p41,
       p42,
       p43,
       p44,
       p45,
       p46,
       p47,
       p48,
       p49,
       p50,
       is_case,
       last_update_date,
       closed_date,
       create_date,
       score,
       alert_id,
       alert_type_internal_id,
       entity_id,
       alert_name,
       priority_internal_id,
       details
FROM reservoir.bv_int_sbv_res_rcm_alerts
WHERE res_dts BETWEEN
 TRUNC(CURRENT_TIMESTAMP) - INTERVAL '1' DAY
 AND TRUNC(CURRENT_TIMESTAMP) - INTERVAL '0' SECOND
AND p33 LIKE 'ZA%'
AND closed_date is null
AND status_internal_id in ('3321')
OFFSET {offset} ROWS
FETCH NEXT {chunk_size} ROWS ONLY;

-- name: loans_data
SELECT ln.loan_key,
       ln.anticipated_num_of_install,
       ln.anticipated_settlement_date,
       ln.delinquency_status,
       ln.down_payment,
       ln.installment_value,
       ln.last_payment_date,
       ln.loan_amount,
       ln.loan_date,
       ln.loan_number,
       ln.loan_status_date,
       ln.number_of_payments,
       ln.opening_commission,
       ln.outstanding_loan_balance,
       ln.total_repayments_value,
       ln.account_sk,
       ln.loan_category_sk,
       ln.loan_curr_sk,
       status.loan_status_desc,
       ln.loan_type_sk,
       ln.entity_sk,
       ln.res_stm_strt_tm
FROM reservoir.bv_int_sbv_res_actimsam_cds_loan ln
INNER JOIN reservoir.bv_int_sbv_res_actimsam_cds_loan_status status
ON ln.loan_status_sk = status.entity_sk
WHERE ln.res_stm_strt_tm BETWEEN
 TRUNC(CURRENT_TIMESTAMP) - INTERVAL '1' DAY
 AND TRUNC(CURRENT_TIMESTAMP) - INTERVAL '0' SECOND
OFFSET {offset} ROWS
FETCH NEXT {chunk_size} ROWS ONLY;

-- name: acc_prty_data
SELECT prty.party_key,
      acct.account_key,
      acct_prty.party_sk,
      acct_prty.account_sk,
      acct.acct_curr_credit_limit,
      acct.acct_curr_st_account_activity,
      acct.acct_curr_st_account_value,
      acct.atm_overdraft,
      acct.customer_type,
      acct.effective_date as acc_effective_date,
      acct.expiration_date as acc_expiration_date,
      acct.face_amount,
      acct.household_id,
      acct.is_active as acc_is_active,
      acct.is_sensitive_sector,
      acct.is_suspect,
      acct.is_anonymous_account,
      acct.number_of_loans,
      acct.number_of_related_parties,
      acct.sam_population_group_cd,
      class.account_classification_desc,
      acct.account_product_sk,
      type.account_type_desc,
      acct.is_high_asset_account,
      prty.client_net_worth,
      prty.effective_date as party_effective_date,
      prty.expiration_date as party_expiration_date,
      prty.is_active as party_is_active,
      prty.is_deceased,
      prty.is_dual_citizenship,
      prty.is_foreign_financial_org,
      prty.is_foreign_official,
      prty.is_insurance_owner,
      prty.is_investments_owner,
      prty.is_loan_owner,
      prty.is_long_saving_owner,
      prty.is_mortgage_owner,
      prty.is_non_resident,
      prty.is_online_customer,
      prty.is_our_employee,
      prty.is_private_banking_client,
      prty.is_saving_owner,
      prty.number_of_dependents,
      prty.number_of_subpoenas,
      prty.sam_is_aml_suspect,
      prty.tax_bracket_sk,
      prty.entity_sk,
      prty.is_external,
      prty.is_financial_org,
      prty.is_government_owned
FROM reservoir.bv_int_sbv_res_actimsam_cds_party prty
INNER JOIN (SELECT DISTINCT party_key,
  							account_sk,
                            account_key,
                            party_sk
        	FROM (SELECT DISTINCT party_key,
              					  account_sk,
                                  account_key,
                                  party_sk
                  FROM reservoir.bv_int_sbv_res_actimsam_cds_party_account_relation ap
            	  INNER JOIN (SELECT DISTINCT alt.p33
            				  FROM reservoir.bv_int_sbv_res_rcm_alerts alt
            				  JOIN reservoir.bv_int_sbv_res_actimprf_sam_prf_res_alert_rules AS rulz
            				  ON alt.alert_id = rulz.alert_id
            				  WHERE ((substring(rulz.rule_id, 0, 5) = 'AML-C'
            				  OR (substring(rulz.rule_id, 0, 5) in ('AML-A', 'AML-E', 'AML-F', 'AML-H', 'AML-M', 'AML-R', 'AML-S', 'AML-U', 'PRJ-N', 'RULE_')
            				  AND substring(alt.p26, 0, 2) not in ('GB', 'IM', 'JE', 'LS', 'MW', 'NA', 'SZ', 'ZW')
            				  )
            				  )
                              AND alt.res_dts BETWEEN
                              TRUNC(CURRENT_TIMESTAMP) - INTERVAL '1' DAY
                              AND TRUNC(CURRENT_TIMESTAMP) - INTERVAL '0' SECOND
                              AND alt.closed_date is null
            				  AND alt.status_internal_id in ('3321')
                              )) as alerts
            	  ON ap.party_key = alerts.p33)) acct_prty
ON prty.party_key = acct_prty.party_key
LEFT JOIN reservoir.bv_int_sbv_res_actimsam_cds_account acct
ON acct_prty.account_key = acct.account_key
INNER JOIN reservoir.bv_int_sb_res_actimsam_cds_account_classification class
ON acct.account_classification_sk = class.entity_sk
INNER JOIN reservoir.bv_int_sbv_res_actimsam_cds_account_type type
ON acct.account_type_sk = type.entity_sk
AND prty.party_key LIKE 'ZA%'
OFFSET {offset} ROWS
FETCH NEXT {chunk_size} ROWS ONLY;

-- name: risk_data
SELECT entity_key,
       risk_level_code_cd,
       ref_entity_sk
FROM reservoir.bv_int_sbv_res_actimsam_cds_risk_level
WHERE res_stm_strt_tm BETWEEN
TRUNC(CURRENT_TIMESTAMP) - INTERVAL '1' DAY
 AND TRUNC(CURRENT_TIMESTAMP) - INTERVAL '0' SECOND
AND entity_key LIKE 'ZA%'
OFFSET {offset} ROWS
FETCH NEXT {chunk_size} ROWS ONLY;