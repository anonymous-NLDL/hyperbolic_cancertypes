import os, sys

import pandas as pd
import numpy as np

def filter_donor(donor_df): 
    """
    Function to filter the donor dataframe to get the histological type and site code based on the tumour histological type and specimen anatomic location in the ICGC metadata.
    Checks that donors that are represented more than once have the same histological type and site code.
    """
    data = {}

    try:
        # Get donor id
        data['donor_id'] = donor_df['donor_id'].unique()[0]
        data['program_id'] = donor_df['program_id'].unique()[0]

        # Filters away the unknown histological types
        donor_df = donor_df[donor_df['tumour_histological_type'].notna()]
        donor_df = donor_df[donor_df['tumour_histological_type'] != 'Unknown']

        # If the donor has more than one row, check that the histological type and site code are the same
        if len(donor_df) > 1: 
            assert len(donor_df['tumour_histological_type'].unique() == 1)
            assert len(donor_df['specimen_anatomic_location'].unique() == 1)

        
        # If the donor doesn't have any histological type, set the histological type and site code to NaN
        if len(donor_df) < 1: 
            histological_type = np.nan
            site_code = np.nan
        
        
        # If the donor has a histological type, get the histological type and site code
        else:
            histological_type = donor_df['tumour_histological_type'].unique().tolist()[0]
            site_code = donor_df['specimen_anatomic_location'].unique().tolist()[0].replace('.', '')
            if len(site_code) == 3: 
                site_code = site_code + '0'
        
        data['Histology/Behavior'] = histological_type
        data['Site Code'] = site_code
    
    except Exception as e: 
        print("WARNING:", e)

    return data

def main(): 
    assert len(sys.argv) == 3, "Usage: python metadata.py <pcawg_dir> <output_name>"
    pcawg_dir, output_name = sys.argv[1], sys.argv[2]
    # PCAWG repository directory is 'DerivedData/PCAWG/' and ICGC repository directory is '../DerivedData/ICGC/'

    # Load needed meta data, cancer type sheets etc.         
    pcawg_graylist = pd.read_csv('../PrimaryData/pcawg_metadata/PCAWG_Graylisted_Donors_-_Graylist_donors_July30_2016.tsv', sep='\t')['icgc_donor_id'].to_list()
    pcawg_excluded = pd.read_csv('../PrimaryData/pcawg_metadata/PCAWG_Excluded_Donors_Samples_-_Excluded_WGS_samples_2016_08_30.tsv', sep='\t')['aliquot_id'].to_list()

    pcawg_specimen_sheet = pd.read_csv('../PrimaryData/pcawg_metadata/pcawg_specimen_histology_August2016_v9.tsv', sep='\t') # TODO - check this is the same as in notebook
    pcawg_donormap = pd.read_csv('../PrimaryData/pcawg_metadata/pcawg_whitelist.txt', sep=' ')

    print("All metadata loaded succesfully\n")
    

    # Load/make file lists
    #pcawg_dir = '../../MomaBioinf/Protected/PCAWG/PCAWG/faststorage/2019_VCF_downloads/SNV_MNV/'
    
    #pcawg_dir = 'DerivedData/PCAWG/'  

    #pcawg_donors = [file.split('/')[-1].split('.')[0] for file in os.listdir(pcawg_dir) if file.endswith('.vcf')]
    pcawg_donors = [file.split('/')[-1].split('.')[0] for file in os.listdir(pcawg_dir) if file.endswith('.vcf.gz')]
    pcawg_donors = [donor for donor in pcawg_donors if donor not in pcawg_excluded] # Remove excluded donors
    print(f"Files in PCAWG repository: {len(pcawg_donors)}")

    ##### PCAWG DATA #####
    # Combine the donors that are in either of the meta data files
    #pcawg_donors = [(pcawg_sample_sheet.loc[pcawg_sample_sheet['aliquot_id'] == donor, 'icgc_donor_id'].values[0], donor) for donor in pcawg_donors if (donor not in pcawg_donormap['value'].values) and donor in pcawg_sample_sheet['aliquot_id'].values] + [(pcawg_donormap.loc[pcawg_donormap['value'] == donor, 'ICGC.Donor'].values[0], donor) for donor in pcawg_donors if donor in pcawg_donormap['value'].values]
    pcawg_donors = [donor for donor in pcawg_donors if donor in pcawg_donormap['ICGC.Donor'].values]

    # Remove gray- and blacklisted files
    pcawg_donors = [donor for donor in pcawg_donors if donor not in pcawg_graylist]

    pcawg_metadata = pcawg_specimen_sheet[pcawg_specimen_sheet['icgc_donor_id'].isin(pcawg_donors)][['icgc_donor_id', 'project_code', 'histology_abbreviation']]
    pcawg_metadata['sample'] = pcawg_metadata['icgc_donor_id']

    pcawg_metadata.drop_duplicates(subset='sample', inplace=True)

    files = [donor for donor in pcawg_donors if donor in pcawg_specimen_sheet['icgc_donor_id'].values]

    print(f"\nPCAWG processed. Kept {len(pcawg_metadata)} donors")


    ##### COMBINE METADATA AND FILE LISTS #####
    
    metadata = pcawg_metadata
    files = [f'{pcawg_dir}/{donor}.vcf.gz' for donor in pcawg_metadata['sample'].tolist()]

    ##### SAVE METADATA AND MAKE FILE LISTS #####
    with open(f'{output_name}_filelist.txt', 'w') as f: 
        for file in files: 
            f.write(file+'\n')

    metadata.to_csv(f'{output_name}_metadata.tsv', sep='\t', index=False)

    print("Metadata and file lists saved")
    print(f"Total number of donors: {len(metadata)}")

if __name__ == '__main__': 
    main()